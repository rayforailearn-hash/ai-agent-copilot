from requests import Response

from entity import Tool
import requests
import time
from utils import logger, RESPONSE_STATUS_CODE_ERROR
import traceback
from tools.tool_manager import ToolManager
from utils import sim_api_key
import json

SENSITIVE_HEADERS = {"x-api-key", "authorization", "api-key", "x-auth-token"}


def _mask_secret(value: str) -> str:
    """对敏感凭证脱敏，避免明文写入日志。"""
    if not value or not isinstance(value, str):
        return "***"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}****{value[-4:]}"


class ToolUseHub:
    def __init__(self, name, timeout: int = 30, retries: int = 3):
        self.name = name
        self.timeout = timeout
        self.retries = retries

    def tool_use(self, tool: Tool, requestBody: dict, idempotency_key: str = None):
        """
        工具调用方法。该方法根据提供的工具对象和请求参数，调用工具的 API 接口。
        - 强制请求超时（默认 30s），防止外部接口挂起拖死工作线程
        - 仅对幂等方法（GET/HEAD/OPTIONS）启用瞬时故障重试，避免写操作重复提交
        - 写操作可选携带 Idempotency-Key 实现端到端幂等
        """
        response = Response()
        response.status_code = RESPONSE_STATUS_CODE_ERROR

        url = f"{tool.api_url}{tool.path}"
        body = dict(requestBody) if requestBody else {}
        method = tool.method.upper()

        try:
            logger.info(f"准备调用工具[{url}：{body}]....")
            param_request = {}
            for param in tool.request_body:
                if param.name in body:
                    if param.in_ == "path":
                        url = url.replace("{" + param.name + "}", str(body[param.name]))
                        body.pop(param.name)
                    elif param.in_ == "query":
                        param_request[param.name] = body[param.name]
                        body.pop(param.name)

            # 创建包含 API 密钥的请求头
            headers = {"X-API-Key": sim_api_key}
            if idempotency_key and method in ("POST", "PUT", "PATCH", "DELETE"):
                headers["Idempotency-Key"] = idempotency_key
            if len(body.keys()) > 0:
                headers["content-type"] = "application/json"

            # 打印请求的详细信息（敏感 Header 自动脱敏）
            self._log_request_details(method, url, headers, param_request, body)

            # 仅对幂等读操作重试，避免 POST/DELETE 造成重复写入
            max_attempts = self.retries if method in ("GET", "HEAD", "OPTIONS") else 1
            request_kwargs = {"headers": headers, "timeout": self.timeout}
            if len(param_request.keys()) > 0:
                request_kwargs["params"] = param_request
            if len(body.keys()) > 0:
                request_kwargs["json"] = body

            last_exc = None
            for attempt in range(max_attempts):
                try:
                    response = requests.request(method, url, **request_kwargs)
                    if response.status_code < 500 or attempt == max_attempts - 1:
                        break
                    logger.warning(f"幂等请求[{method} {url}]返回 {response.status_code}，第 {attempt + 1} 次重试...")
                except requests.RequestException as req_err:
                    last_exc = req_err
                    if attempt == max_attempts - 1:
                        raise
                    logger.warning(f"幂等请求[{method} {url}]网络异常: {req_err}，第 {attempt + 1} 次重试...")
                time.sleep(min(2 ** attempt, 4))

            # 获取并记录剩余调用次数
            remaining_calls = response.headers.get('X-Remaining-Calls', 'N/A')
            logger.info(f"API 调用成功，剩余调用次数: {remaining_calls}")
        except Exception as e:
            logger.error(f"调用工具[{url}：{body}]失败: {e}\n{traceback.format_exc()}")
            return response

        return response

    def _log_request_details(self, method, url, headers, params, body):
        """
        打印请求的详细信息（自动遮蔽认证/密钥类请求头）
        """
        log_lines = [
            "======= 请求详情 =======",
            f"请求方法: {method}",
            f"请求URL: {url}",
            "请求头:"
        ]

        for key, value in headers.items():
            display_val = _mask_secret(value) if key.lower() in SENSITIVE_HEADERS else value
            log_lines.append(f"  {key}: {display_val}")

        log_lines.append("查询参数:")
        if params:
            for key, value in params.items():
                log_lines.append(f"  {key}: {value}")
        else:
            log_lines.append("  无")

        log_lines.append("请求体:")
        if body:
            try:
                formatted_body = json.dumps(body, ensure_ascii=False, indent=2)
                log_lines.append(formatted_body)
            except Exception:
                log_lines.append(str(body))
        else:
            log_lines.append("  无")

        log_lines.append("====================")

        logger.info("\n".join(log_lines))