"""v2 生产化加固单元测试：
- ToolUseHub 超时控制、幂等 GET 重试、POST 禁止盲目重试、Idempotency-Key、日志密钥脱敏
- 参数提取 Prompt 自动注入当前服务器时间（解决相对时间如"昨天"解析问题）
- TaskManager.try_claim_task_for_feedback 乐观锁 CAS 防重入
- ToolManager 复用已有 MongoDB 连接，不再在并发路径调用 disconnect()
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import requests
import pytest

from conftest import make_param, make_tool


class TestToolUseHubHardening:

    @patch("tools.tool_use_hub.time.sleep")
    @patch("tools.tool_use_hub.requests.request")
    def test_get_retries_on_5xx_with_timeout(self, mock_request, mock_sleep):
        from tools.tool_use_hub import ToolUseHub

        hub = ToolUseHub("test", timeout=15, retries=3)
        tool = make_tool("query_order", [make_param("orderId", "int32", in_="query")])
        tool.api_url = "http://example.com"
        tool.path = "/orders"
        tool.method = "GET"

        resp_503 = MagicMock(status_code=503, headers={})
        resp_200 = MagicMock(status_code=200, text='{"ok": true}', headers={"X-Remaining-Calls": "10"})
        mock_request.side_effect = [resp_503, resp_200]

        payload = {"orderId": 42}
        resp = hub.tool_use(tool, payload)

        assert resp.status_code == 200
        assert mock_request.call_count == 2
        assert mock_request.call_args.kwargs["timeout"] == 15
        # 不原地污染调用方入参
        assert payload == {"orderId": 42}

    @patch("tools.tool_use_hub.requests.request")
    def test_post_does_not_retry_and_sends_idempotency_key(self, mock_request):
        from tools.tool_use_hub import ToolUseHub

        hub = ToolUseHub("test", timeout=20, retries=3)
        tool = make_tool("create_order", [make_param("productId", "int32", in_="body")])
        tool.api_url = "http://example.com"
        tool.path = "/orders"
        tool.method = "POST"

        mock_request.side_effect = requests.Timeout("timed out")

        resp = hub.tool_use(tool, {"productId": 1}, idempotency_key="task-1:step-2")

        # 非幂等 POST 仅尝试 1 次，避免重复建单
        assert mock_request.call_count == 1
        assert mock_request.call_args.kwargs["headers"]["Idempotency-Key"] == "task-1:step-2"
        assert mock_request.call_args.kwargs["timeout"] == 20
        assert resp.status_code == 404

    def test_secret_masking_in_logs(self):
        from tools.tool_use_hub import ToolUseHub, _mask_secret

        assert _mask_secret("sk-1234567890abcdef") == "sk-1****cdef"
        assert _mask_secret("short") == "***"

        hub = ToolUseHub("test")
        with patch("tools.tool_use_hub.logger") as mock_logger:
            hub._log_request_details(
                "POST",
                "http://example.com/orders",
                {"X-API-Key": "sk-super-secret-value-9999", "Authorization": "Bearer abcdefghijklmnop"},
                {},
                {"productId": 1},
            )
            logged_msg = mock_logger.info.call_args[0][0]
            assert "sk-super-secret-value-9999" not in logged_msg
            assert "Bearer abcdefghijklmnop" not in logged_msg
            assert "****" in logged_msg


class TestRelativeDatetimePromptInjection:

    def test_injects_server_time_for_datetime_params(self):
        from prompt.general_prompts import PromptModelHub

        hub = PromptModelHub("")
        p1 = make_param("startTime", "date-time")
        p1.description = "开始时间"
        p2 = make_param("endTime", "date-time")
        p2.description = "结束时间"
        params = [p1, p2]
        fixed_now = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)
        prompt = hub.gen_get_all_parameters_prompt("帮我查一下昨天的订单", params, current_time=fixed_now)

        assert "2026-12-07T10:00:00Z" in prompt
        assert "昨天" in prompt

    def test_skips_time_injection_for_non_datetime_params(self):
        from prompt.general_prompts import PromptModelHub

        hub = PromptModelHub("")
        p1 = make_param("productName", "string")
        p1.description = "产品名称"
        prompt = hub.gen_get_all_parameters_prompt("查询苹果的产品信息", [p1])

        assert "Current server UTC datetime" not in prompt


class TestTaskManagerOptimisticLock:

    def test_try_claim_task_cas_success_and_duplicate_reject(self):
        from tasks.task_manager import TaskManager
        from utils import TASK_STATUS_WAIT_CONFIRM, TASK_STATUS_RUNNING

        tm = TaskManager.__new__(TaskManager)
        mock_qs = MagicMock()
        mock_qs.update_one.side_effect = [1, 0]

        with patch("tasks.task_manager.Task") as mock_task_cls:
            mock_task_cls.objects.return_value = mock_qs

            # 首次抢占成功
            assert tm.try_claim_task_for_feedback("task-123", expected_version=2) is True
            mock_task_cls.objects.assert_called_with(
                task_id="task-123",
                status=TASK_STATUS_WAIT_CONFIRM,
                version=2,
            )
            mock_qs.update_one.assert_called_with(
                set__status=TASK_STATUS_RUNNING,
                set__system_output="正在处理您的选择",
                inc__version=1,
            )

            # 第二次并发双击抢占被拦截
            assert tm.try_claim_task_for_feedback("task-123", expected_version=2) is False


class TestToolManagerConnectionReuse:

    def test_reuses_existing_mongo_connection_without_disconnect(self):
        existing_conn = MagicMock()
        mock_connect = MagicMock()
        mock_disconnect = MagicMock()
        with patch.multiple(
            "tools.tool_manager",
            get_connection=MagicMock(return_value=existing_conn),
            connect=mock_connect,
            disconnect=mock_disconnect,
            CustomizeMilvus=MagicMock(),
            get_qwen_reranker_instance=MagicMock(),
            model_api_key="sk-test",
        ):
            from tools.tool_manager import ToolManager

            mgr = ToolManager("127.0.0.1", "tools", 27017, "http://localhost:19530", "tool_db")
            assert mgr.mongoClient is existing_conn
            mock_disconnect.assert_not_called()
            mock_connect.assert_not_called()
            assert mgr.tool_cache.maxsize == 1000
