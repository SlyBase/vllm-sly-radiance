"""Inkling-2 tool-call grammar (sly/patch_inkling2_tool_grammar.py, issue #285).

The patch is applied to a copy of the pinned vLLM `vllm/parser/inkling.py`; the patched
`InklingParser.adjust_request` then runs against a stub request and the grammar it sets is
compiled with the real xgrammar and walked token by token. What it must do:

  * a turn without a tool call (thinking blocks + a text block, e.g. `[SILENT]`) stays allowed:
    the first 1.15.4 grammar admitted nothing but a bare `{"name":..,"args":..}` object, so every
    request with `tools` lost its reasoning and its final answer;
  * a tool call (`<|content_invoke_tool_json|>` + JSON + `<|end_message|>`) stays allowed;
  * inside the tool-call JSON an unescaped double quote in a string value is rejected (issue #285).

Skipped without the pinned vLLM tree (env INKLING_VLLM_SRC) or without xgrammar.
"""
import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

xgr = pytest.importorskip("xgrammar")
st = pytest.importorskip("xgrammar.structural_tag")

ROOT = Path(__file__).resolve().parents[3]
PATCH = ROOT / "sly" / "patch_inkling2_tool_grammar.py"
SRC = os.environ.get("INKLING_VLLM_SRC")
if not (SRC and Path(SRC, "parser", "inkling.py").exists()):
    pytest.skip("pinned vLLM tree (INKLING_VLLM_SRC) missing", allow_module_level=True)

SPECIAL = ["<|message_model|>", "<|content_thinking|>", "<|content_text|>",
           "<|content_invoke_tool_json|>", "<|end_message|>", "<|eos|>"]
CHARS = [chr(c) for c in range(32, 127)] + ["\n", "\u00fc"]
VOCAB = SPECIAL + CHARS
ID = {t: i for i, t in enumerate(VOCAB)}
TOOL = '<|content_invoke_tool_json|>{"name":"terminal","args":{"command":"ls"}}<|end_message|>'


@pytest.fixture(scope="module")
def adjust_request(tmp_path_factory):
    tree = tmp_path_factory.mktemp("vllm")
    target = tree / "vllm" / "parser"
    target.mkdir(parents=True)
    (target / "inkling.py").write_text(Path(SRC, "parser", "inkling.py").read_text())
    env = dict(os.environ, RADIANCE_PATCH_TARGET_DIR=str(tree), PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, str(PATCH)], check=True, env=env, cwd=ROOT)
    src = (target / "inkling.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "adjust_request")
    body = textwrap.dedent(ast.get_source_segment(src, fn))
    ns = {k: getattr(st, k) for k in dir(st) if k.endswith("Format")}
    ns.update(StructuralTag=xgr.StructuralTag, json=__import__("json"),
              StructuredOutputsParams=lambda structural_tag: NS(structural_tag=structural_tag),
              ChatCompletionRequest=type("ChatCompletionRequest", (), {}),
              ResponsesRequest=type("ResponsesRequest", (), {}),
              structured_outputs_to_format=lambda so: None,
              INKLING_CONTROL_TOKENS=(), CONTINUATION=None, continuation_prefix=lambda m: None,
              MESSAGE_MODEL=SPECIAL[0], CONTENT_THINKING=SPECIAL[1], CONTENT_TEXT=SPECIAL[2],
              CONTENT_INVOKE_TOOL_JSON=SPECIAL[3], END_MESSAGE=SPECIAL[4])
    exec(f"class Base:\n    def adjust_request(self, r):\n        return r\n"
         f"class Parser(Base):\n{textwrap.indent(body, '    ')}", ns)
    parser = ns["Parser"]()
    parser._is_inkling2, parser.vocab = True, ID

    def run(tools=True):
        req = NS(tools=[{"type": "function"}] if tools else None, tool_choice="auto", response_format=None,
                 structured_outputs=None, extract_structured_outputs=lambda: None)
        parser.adjust_request(req)
        return req.structured_outputs

    return run


def tokens(text):
    """Special tokens whole, every other character on its own."""
    ids, i = [], 0
    while i < len(text):
        tok = next((s for s in SPECIAL if text.startswith(s, i)), text[i])
        ids.append(ID[tok])
        i += len(tok)
    return ids


def walk(grammar, text):
    """Feed `text` + eos; index of the first token the grammar refuses, or None when the turn is accepted."""
    info = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, vocab_size=len(VOCAB),
                             stop_token_ids=[ID["<|eos|>"]])
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(grammar.structural_tag))
    for n, t in enumerate(tokens(text) + [ID["<|eos|>"]]):
        if not matcher.accept_token(t):
            return n
    return None


def test_thinking_and_text_answer_without_tool_call_is_allowed(adjust_request):
    turn = ("<|message_model|><|content_thinking|>no brief, so silent<|end_message|>"
            "<|message_model|><|content_text|>[SILENT]<|end_message|>")
    assert walk(adjust_request(), turn) is None


def test_tool_call_after_thinking_is_allowed(adjust_request):
    turn = "<|message_model|><|content_thinking|>list it<|end_message|><|message_model|>" + TOOL
    assert walk(adjust_request(), turn) is None


def test_unescaped_quote_inside_tool_call_string_is_rejected(adjust_request):
    bad = ('<|message_model|><|content_invoke_tool_json|>'
           '{"name":"web","args":{"query":"say "hi" now"}}<|end_message|>')
    # the quote before `hi` closes the string, so `h` is the first token the grammar refuses
    assert walk(adjust_request(), bad) == len(tokens(bad[:bad.index('hi" now')]))


def test_no_tools_no_grammar(adjust_request):
    assert adjust_request(tools=False) is None


# Everything below is legitimate model output. The grammar exists to stop one thing (a raw quote inside a
# string value); every case that a working 1.15.3 turn can contain must stay reachable.
M, TH, TX, TJ, E = ("<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                    "<|content_invoke_tool_json|>", "<|end_message|>")


def call(payload):
    return f"{M}{TJ}{payload}{E}"


ALLOWED = {
    "empty args": call('{"name":"clock","args":{}}'),
    "nested args, null, array, number, bool": call(
        '{"name":"f","args":{"a":{"b":[1,2.5,-3e2,null,true]},"s":"x"}}'),
    "unicode and escapes in a string": call(
        '{"name":"terminal","args":{"command":"echo \\"hi\\" \\\\ \\n \\u00fc \u00fc"}}'),
    "pretty printed json": call('{\n  "name": "f",\n  "args": {\n    "k": "v"\n  }\n}'),
    "mcp style tool name": call('{"name":"mcp__slybase_wp__execute-ability.v2","args":{"x":1}}'),
    "args before name": call('{"args":{"x":1},"name":"f"}'),
    "extra key next to name/args": call('{"name":"f","args":{},"id":"call_1"}'),
    "two tool calls in one turn": call('{"name":"a","args":{}}') + call('{"name":"b","args":{"x":1}}'),
    "text block, then a tool call": f"{M}{TX}let me look{E}" + call('{"name":"a","args":{}}'),
    "thinking, text, tool call": f"{M}{TH}plan{E}{M}{TX}ok{E}" + call('{"name":"a","args":{}}'),
    "tool call, then closing text": call('{"name":"a","args":{}}') + f"{M}{TX}done{E}",
}


@pytest.mark.parametrize("name", ALLOWED)
def test_legitimate_turn_is_not_blocked(adjust_request, name):
    assert walk(adjust_request(), ALLOWED[name]) is None, name
