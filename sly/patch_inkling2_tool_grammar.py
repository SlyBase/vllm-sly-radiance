#!/usr/bin/env python3
"""Inkling-2 tool-call grammar (issue #285), opt-in source patch.

When `tools` are present and no client `response_format` is set, constrain the JSON inside a tool
call, so the decoder cannot emit an unescaped quote inside a string value (the model sometimes
produces malformed JSON: a raw double quote inside the `query` argument, which vLLM's tool-call
parser cannot parse).

The grammar is a `TokenTriggeredTagsFormat`: everything stays free (thinking blocks, the text
block, the stop token) until the model emits `<|content_invoke_tool_json|>`; from there to
`<|end_message|>` the payload must be a JSON object with a string `name` and an object `args` (any key order, extra keys
allowed: the grammar only has to make a string value well-formed). 1.15.4 put the JSON
schema on the whole turn instead, which allowed nothing but a bare JSON object: no reasoning, no
text answer, and every tool call came back as plain text in `content`.

Two independent hunks:
1. import: add `JSONSchemaFormat`, `TagFormat`, `TokenTriggeredTagsFormat` to the
   `xgrammar.structural_tag` import
2. logic: extend `InklingParser.adjust_request` (Inkling 2 only) with a tool-call branch that sets
   `request.structured_outputs` to that grammar, sets `_grammar_from_parser = True` and returns early.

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

SIGNATURE = "# radiance: inkling2 tool-call grammar, token-triggered (issue #285)"

# 1. imports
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
    "    TagFormat,\n"
    "    TokenFormat,\n"
    "    TokenTriggeredTagsFormat,\n"
    ")\n"
)
apply(PATH, OLD_IMPORT, NEW_IMPORT, "TokenTriggeredTagsFormat", "imports: tool-call grammar formats")

# 2. logic: tool-call grammar branch (after the Inkling-2 guard, before the response_format branch)
OLD_ANCHOR = (
    "        request = super().adjust_request(request)\n"
    "        if not self._is_inkling2:\n"
    "            return request\n"
)
NEW_BLOCK = OLD_ANCHOR + (
    "        " + SIGNATURE + "\n"
    "        if request.tools and request.tool_choice in (\"auto\", None):\n"
    "            structured_outputs_check = request.extract_structured_outputs()\n"
    "            if structured_outputs_check is None or (\n"
    "                structured_outputs_check.json is None\n"
    "                and not structured_outputs_check.json_object\n"
    "            ):\n"
    "                invoke = self.vocab[CONTENT_INVOKE_TOOL_JSON]\n"
    "                tag = StructuralTag(\n"
    "                    format=TokenTriggeredTagsFormat(\n"
    "                        trigger_tokens=[invoke],\n"
    "                        tags=[\n"
    "                            TagFormat(\n"
    "                                begin=TokenFormat(token=invoke),\n"
    "                                content=JSONSchemaFormat(\n"
    "                                    json_schema={\n"
    "                                        \"type\": \"object\",\n"
    "                                        \"properties\": {\n"
    "                                            \"name\": {\"type\": \"string\"},\n"
    "                                            \"args\": {\"type\": \"object\"},\n"
    "                                        },\n"
    "                                        \"required\": [\"name\", \"args\"],\n"
    "                                        \"additionalProperties\": True,\n"
    "                                    },\n"
    "                                    any_order=True,\n"
    "                                ),\n"
    "                                end=TokenFormat(token=self.vocab[END_MESSAGE]),\n"
    "                            )\n"
    "                        ],\n"
    "                    )\n"
    "                )\n"
    "                grammar = StructuredOutputsParams(structural_tag=json.dumps(tag.model_dump()))\n"
    "                request.structured_outputs = grammar\n"
    "                if isinstance(request, ChatCompletionRequest):\n"
    "                    request.response_format = None\n"
    "                request._grammar_from_parser = True\n"
    "                return request\n"
)
apply(PATH, OLD_ANCHOR, NEW_BLOCK, SIGNATURE, "tool-call grammar branch")
