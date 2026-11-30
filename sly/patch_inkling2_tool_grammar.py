#!/usr/bin/env python3
"""Inkling-2 tool-call grammar (issue #285), opt-in source patch.

When `tools` are present and no client `response_format` is set, constrain the tool-call
envelope with a JSONSchemaFormat grammar, so the decoder cannot emit an unescaped quote
inside a tool-call string value (the model sometimes produces malformed JSON: a raw
double quote inside the `query` argument, which vLLM's tool-call parser cannot parse).

Two independent hunks:
1. import: add `JSONSchemaFormat` to the `xgrammar.structural_tag` import
2. logic: extend `InklingParser.adjust_request` with a tool-call branch that sets
   `request.structured_outputs` to a `StructuralTag(format=JSONSchemaFormat(...))`
   grammar, sets `_grammar_from_parser = True` and returns early.

NOOP on a vLLM without `vllm/parser/inkling.py`.  Idempotent.
"""
import os
import sys
import sysconfig
from pathlib import Path

from _patchlib import apply

SP = Path(os.environ.get("RADIANCE_PATCH_TARGET_DIR") or sysconfig.get_paths()["purelib"])
PATH = SP / "vllm" / "parser" / "inkling.py"

if not PATH.exists():
    print("  NOOP  inkling2 tool_grammar: this vLLM has no vllm/parser/inkling.py")
    raise SystemExit(0)

SIGNATURE = "# radiance: inkling2 tool-call grammar (issue #285)"

# 1. import: add JSONSchemaFormat
OLD_IMPORT = (
    "from xgrammar.structural_tag import (\n"
    "    AnyTextFormat,\n"
    "    Format,\n"
    "    SequenceFormat,\n"
    "    StarFormat,\n"
    "    TokenFormat,\n"
    ")\n"
)
NEW_IMPORT = (
    "from xgrammar.structural_tag import (\n"
    "    AnyTextFormat,\n"
    "    Format,\n"
    "    JSONSchemaFormat,\n"
    "    SequenceFormat,\n"
    "    StarFormat,\n"
    "    TokenFormat,\n"
    ")\n"
)
apply(PATH, OLD_IMPORT, NEW_IMPORT, "JSONSchemaFormat", "imports: JSONSchemaFormat")

# 2. logic: tool-call grammar branch
OLD_ANCHOR = (
    "        request = super().adjust_request(request)\n"
    "        if not self._is_inkling2:\n"
    "            return request\n"
)
NEW_BLOCK = (
    "        request = super().adjust_request(request)\n"
    "        " + SIGNATURE + "\n"
    "        if request.tools and request.tool_choice in (\"auto\", None):\n"
    "            structured_outputs_check = request.extract_structured_outputs()\n"
    "            if structured_outputs_check is None or (\n"
    "                structured_outputs_check.json is None\n"
    "                and not structured_outputs_check.json_object\n"
    "            ):\n"
    "                json_format = JSONSchemaFormat(\n"
    "                    json_schema={\n"
    "                        \"type\": \"object\",\n"
    "                        \"properties\": {\n"
    "                            \"name\": {\"type\": \"string\"},\n"
    "                            \"args\": {\"type\": \"object\"},\n"
    "                        },\n"
    "                        \"required\": [\"name\", \"args\"],\n"
    "                        \"additionalProperties\": False,\n"
    "                    }\n"
    "                )\n"
    "                tag = StructuralTag(format=json_format)\n"
    "                grammar = StructuredOutputsParams(structural_tag=json.dumps(tag.model_dump()))\n"
    "                request.structured_outputs = grammar\n"
    "                if isinstance(request, ChatCompletionRequest):\n"
    "                    request.response_format = None\n"
    "                request._grammar_from_parser = True\n"
    "                return request\n"
    "        if not self._is_inkling2:\n"
    "            return request\n"
)
apply(PATH, OLD_ANCHOR, NEW_BLOCK, SIGNATURE, "tool-call grammar branch")
