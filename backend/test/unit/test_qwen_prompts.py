"""测试 Qwen 专用 Prompt 覆盖"""

import os
import sys
import pytest
from unittest.mock import MagicMock, patch

# 确保 test/ 目录在 sys.path 中，使 `from conftest import` 可解析
_test_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _test_dir not in sys.path:
    sys.path.insert(0, _test_dir)


class TestQwenPromptOverrides:
    """Qwen 模型专用 prompt 模板"""

    @classmethod
    def setup_class(cls):
        from prompt.qwen_model_prompts import QwenModelPromptHub
        cls.hub = QwenModelPromptHub("", "qwen-max-0919")

    def test_has_both_version_constants(self):
        from prompt.qwen_model_prompts import QwenModelPromptHub
        # Qwen 覆盖的 4 个方法各自有专用版本号
        assert QwenModelPromptHub.VERSION_QWEN_ROOT_TASK == "v1.0"
        assert QwenModelPromptHub.VERSION_QWEN_PARAM_TASK == "v1.0"
        assert QwenModelPromptHub.VERSION_QWEN_SUBTASK_CONTEXT == "v1.0"
        assert QwenModelPromptHub.VERSION_QWEN_PARAM_EXTRACTION == "v1.0"
        # 工具选择未覆盖（由父类统一实现），因此不应存在 Qwen 专用版本号
        assert not hasattr(QwenModelPromptHub, "VERSION_QWEN_TOOL_SELECTION")

    def test_get_root_task_prompt_text(self):
        text = self.hub.get_root_task_prompt_text()
        assert "API tool planning expert" in text
        assert "is_single" in text
        assert "{query}" in text
        assert "{tool_descs}" in text

    def test_get_param_task_prompt_text(self):
        text = self.hub.get_param_task_prompt_text()
        assert "API tool invocation master" in text
        assert "{query}" in text
        assert "{params}" in text
        assert "{missing_param}" in text

    def test_param_task_prompt_allows_use_of_extracted_values(self):
        """Qwen 补全查询 prompt 允许使用已提取参数值定位缺失参数（回归：修复空泛查询）"""
        text = self.hub.get_param_task_prompt_text()
        # 不再要求"已提取参数不得出现在语句中"（旧规则导致补全查询丢失可用查询条件）
        assert "should not appear in the statement" not in text
        # 允许将已提取值作为查询条件
        assert "MAY appear in the statement" in text
        # 内置示例：通过配送区域"南京"定位物流供应商
        assert "请查询能够配送南京的物流供应商信息" in text
        # 规则 1：按用户请求生成针对性定语
        assert "targeted attributive" in text

    def test_gen_root_task_prompt_with_empty_query(self):
        result = self.hub.gen_root_task_prompt("", [])
        assert result is None

    def test_gen_root_task_prompt_with_query(self):
        from conftest import make_tool, make_param
        tools = [make_tool("tool1", [make_param("p1", "string")])]
        tools[0].name_for_model = "tool1"
        tools[0].name_for_human = "查询产品"
        tools[0].description = "查询产品信息"
        prompt = self.hub.gen_root_task_prompt("测试查询", tools)
        assert prompt is not None
        assert "测试查询" in prompt

    def test_gen_param_task_prompt(self):
        prompt = self.hub.gen_param_task_prompt("测试", '{"p1":"v1"}', "supplierId: 供应商ID")
        assert prompt is not None
        assert "测试" in prompt

    def test_gen_subtask_context_prompt_with_empty_query(self):
        result = self.hub.gen_subtask_context_prompt("", [])
        assert result is None

    def test_gen_subtask_context_prompt(self):
        context = [{"label": "tool1", "result": "ok", "task_description": "test task"}]
        prompt = self.hub.gen_subtask_context_prompt("测试查询", context)
        assert prompt is not None
        assert "测试查询" in prompt
        assert "tool1" in prompt

    def test_get_all_parameters_prompt_text(self):
        text = self.hub.get_all_parameters_prompt_text()
        assert "arguments" in text
        assert "{query}" in text
        assert "{arguments}" in text

    def test_inherits_base_versions(self):
        from prompt.general_prompts import PromptModelHub
        assert self.hub.VERSION_ROOT_TASK == "v2.0"
        assert self.hub.VERSION_TOOL_SELECTION == "v2.0"

    def test_desc_attribute_set(self):
        assert "qwen" in self.hub.use_desc.lower()
