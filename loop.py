"""
COMS 4701 Coding 5, Parts B and C: the agent loop.

You write this file in three layers, from the bottom up:

    1. Messages   seven small functions that build what is sent to the model
                  and take apart what comes back (Part B)
    2. call_tool  run one tool safely (Part C)
    3. Policies   run_greedy and run_react (Part B)

The handout states what each function must do. The docstrings repeat the
exact format the tests check.

No API key is needed. The tests pass in a scripted model (see
harness/fake_model.py) that replies the same way every time, and that
rejects a badly formed request the way the real API does.

To see the real requests and responses of any run:

    python3 -m tests.show react_asks_then_acts --raw

Name: helena mo
UNI: hm3194
"""

from __future__ import annotations

import json
from typing import Any, Callable

from agent.prompt import SYSTEM_PROMPT
from agent.tools import TOOL_SCHEMAS, WRITE_TOOLS, build_tools
from harness.faults import ToolFailure
from harness.retail_env import RetailEnv
from harness.trace_schema import MAX_STEPS

MODEL = "claude-haiku-4-5"
MAX_TOKENS = 1024
MAX_ATTEMPTS = 3  # how many times call_tool may try one tool call, in total

# ---------------------------------------------------------------------------
# Part B, layer 1: messages
#
# A model is a function from a REQUEST to a RESPONSE. Both are plain data.
#
# The request is a dict. Its "messages" list is the whole conversation so
# far. The model remembers nothing between calls: whatever it should know,
# you send again, every time.
#
# The response has .content, a list of BLOCKS, and .usage, the token counts.
# A block has .type, and then
#     type "text":      .text                  words
#     type "tool_use":  .id, .name, .input     a request to run a tool
#
# A response may hold several blocks: usually some text, then zero or more
# tool_use blocks.
# ---------------------------------------------------------------------------


def build_request(messages: list[dict[str, Any]], allow_tools: bool = True) -> dict[str, Any]:
    """
    The request to send to the model: a dict with exactly these keys.

        "model"       MODEL
        "max_tokens"  MAX_TOKENS
        "system"      SYSTEM_PROMPT
        "tools"       TOOL_SCHEMAS
        "messages"    messages

    When allow_tools is False, add one more key:

        "tool_choice" {"type": "none"}

    This tells the model to answer in words. The tools stay in the request
    either way: the model still needs to know what was called earlier.
    """
    request = {"model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM_PROMPT,
               "tools": TOOL_SCHEMAS, "messages": messages}
    if not allow_tools:
        request["tool_choice"] = {"type": "none"}
    return request


def text_of(response: Any) -> str:
    """
    The words in a response: the .text of every text block, joined with a
    newline, with spaces and newlines removed from both ends. A response with
    no text block gives "".
    """
    return "\n".join(b.text for b in response.content if b.type == "text").strip()


def tool_uses_of(response: Any) -> list[Any]:
    """The tool_use blocks of a response, in order (maybe an empty list)."""
    return [b for b in response.content if b.type == "tool_use"]


def assistant_message(response: Any) -> dict[str, Any]:
    """
    The response as a message, so it can go back into the conversation.

        {"role": "assistant", "content": [block, block, ...]}

    Each block of the response becomes a dict, in the same order:

        text block      {"type": "text", "text": <its text>}
        tool_use block  {"type": "tool_use", "id": <id>, "name": <name>, "input": <input>}

    Leave out a text block whose text is empty or only spaces: the API
    rejects empty text.
    """
    content = []
    for b in response.content:
        if b.type == "text" and b.text.strip():
            content.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return {"role": "assistant", "content": content}


def user_message(text: str) -> dict[str, Any]:
    """A message from the customer: {"role": "user", "content": text}."""
    return {"role": "user", "content": text}


def tool_result(tool_use_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """
    One tool result, as a block:

        {"type": "tool_result", "tool_use_id": tool_use_id, "content": json.dumps(result)}

    The id ties the result to the tool_use block that asked for it. The
    content is text, so the result dict is turned into a JSON string.

    A block is not a message. The results for one response travel together
    in ONE message:  {"role": "user", "content": [block, block, ...]}
    """
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": json.dumps(result)}


def tokens_of(response: Any) -> dict[str, int]:
    """
    The four token counts of a response, under the names the trace uses.

        trace name            response.usage attribute
        "input_tokens"        input_tokens
        "output_tokens"       output_tokens
        "cache_read_tokens"   cache_read_input_tokens
        "cache_write_tokens"  cache_creation_input_tokens

    The API sometimes reports None for a count. Record None as 0.
    """
    u = response.usage
    return {"input_tokens": getattr(u, "input_tokens", 0) or 0,
            "output_tokens": getattr(u, "output_tokens", 0) or 0,
            "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}


# ---------------------------------------------------------------------------
# Two helpers, written for you.
# ---------------------------------------------------------------------------


def ask_model(client: Any, messages: list[dict[str, Any]], allow_tools: bool = True) -> Any:
    """Send the conversation to the model and return its response."""
    return client.messages.create(**build_request(messages, allow_tools))


def add_step(
    trace: list[dict[str, Any]],
    action: str,
    result_summary: str,
    thought: str | None = None,
    tool: str | None = None,
    args: dict[str, Any] | None = None,
    tokens: dict[str, int] | None = None,
) -> None:
    """
    Append one step to the trace.

    action is "user_message", "tool_call" or "final_answer". Pass tokens
    only on the FIRST step that a model response produces; leave it out
    (zeros) on the others.
    """
    zero = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    trace.append(
        {
            "step": len(trace),
            "thought": thought or None,
            "action": action,
            "tool": tool,
            "args": args,
            "result_summary": result_summary,
            **(tokens or zero),
        }
    )


# ---------------------------------------------------------------------------
# Part C: run one tool safely
# ---------------------------------------------------------------------------


def call_tool(tools: dict[str, Callable[..., Any]], name: str, args: Any) -> dict[str, Any]:
    """
    Run tools[name](**args) and return a dict. NEVER raise.

    A tool call can go wrong in several ways. Handle each one:

      what happened                           what to return
      name is not in tools                    {"error": "unknown_tool"}
      args is not a dict, or the call         {"error": "bad_arguments"}
        raises TypeError
      the call raises ToolFailure (a          try again, up to MAX_ATTEMPTS
        timeout: the tool did NOT run)          tries in total, then
                                                {"error": "timeout"}
      a READ tool returns an empty value      try again (it counts as a try),
        (exactly {}, [], "" or None)            then {"error": "empty_result"}
      a WRITE tool returns an empty value     {"error": "unknown_outcome"},
        (the change DID happen)                 and do NOT try again
      the call raises anything else           {"error": "tool_crashed"}
      it worked                               the tool's own result

    A write tool is one whose name is in WRITE_TOOLS. You may add a
    "message" key to any error dict.

    Only the four values above are "empty". {"products": []} is a normal
    result. Timeouts and empty values share the one limit of MAX_ATTEMPTS
    tries; when the limit is reached, the error names what happened on the
    LAST try.
    """
    if not isinstance(name, str) or name not in tools:
        return {"error": "unknown_tool"}
    if not isinstance(args, dict):
        return {"error": "bad_arguments"}
    for _ in range(MAX_ATTEMPTS):
        try:
            result = tools[name](**args)
        except TypeError:
            return {"error": "bad_arguments"}
        except ToolFailure:
            error = "timeout"
            continue
        except Exception:
            return {"error": "tool_crashed"}
        if result is None or result == {} or result == [] or result == "":
            if name in WRITE_TOOLS:
                return {"error": "unknown_outcome"}
            error = "empty_result"
            continue
        return result
    return {"error": error}


# ---------------------------------------------------------------------------
# Part B, policy 1: greedy
# ---------------------------------------------------------------------------


def run_greedy(user: Any, client: Any, tools: dict[str, Callable[..., Any]]) -> dict[str, Any]:
    """
    Policy 1: at most one tool call, then an answer.

    Returns {"answer": str, "trace": list}. What a correct run looks like
    (handout, Part B, section 4):

      - It starts from user.opening() and never calls user.respond().
      - It calls the model once or twice, never more.
      - If the first response asks for no tool, its text is the answer.
      - Otherwise ONLY the first tool it asks for is run, with call_tool.
        Every other tool_use in that response still gets a tool result:
        {"error": "not_run"}, and no trace step.
      - The second model call is made with allow_tools=False, and its text
        is the answer.
    """
    opening = user.opening()
    messages = [user_message(opening)]
    trace = []
    add_step(trace, "user_message", opening)
    response = ask_model(client, messages)
    uses = tool_uses_of(response)
    thought = text_of(response)
    if uses:
        messages.append(assistant_message(response))
        results = []
        for i, use in enumerate(uses):
            if i == 0:
                result = call_tool(tools, use.name, use.input)
                add_step(trace, "tool_call", json.dumps(result), thought=thought,
                         tool=use.name, args=use.input, tokens=tokens_of(response))
            else:
                result = {"error": "not_run"}
            results.append(tool_result(use.id, result))
        messages.append({"role": "user", "content": results})
        response = ask_model(client, messages, allow_tools=False)
    answer = text_of(response)
    add_step(trace, "final_answer", answer, tokens=tokens_of(response))
    return {"answer": answer, "trace": trace}


# ---------------------------------------------------------------------------
# Part B, policy 2: ReAct
# ---------------------------------------------------------------------------


def run_react(user: Any, client: Any, tools: dict[str, Callable[..., Any]]) -> dict[str, Any]:
    """
    Policy 2: think, act, observe, repeat.

    Returns {"answer": str, "trace": list}. What a correct run looks like
    (handout, Part B, section 5):

      - Every tool the model asks for is run with call_tool, in order, and
        gets one tool_call step. All the results of one response go back in
        one user message.
      - Text with no tool request is a message to the customer while
        user.exhausted is False: send it with user.respond(), record a
        user_message step, and give the reply to the model.
      - Text with no tool request is the final answer once user.exhausted
        is True.
      - The trace never has more than MAX_STEPS steps, and its last step is
        always the final_answer. The model is not asked again once the
        trace has MAX_STEPS - 1 steps, except for one last call with
        allow_tools=False that produces the answer. A tool that would be
        step MAX_STEPS or later is not run: it gets the result
        {"error": "step_limit"} and no trace step.
    """
    opening = user.opening()
    messages = [user_message(opening)]
    trace = []
    add_step(trace, "user_message", opening)
    while True:
        forced = len(trace) >= MAX_STEPS - 1
        response = ask_model(client, messages, allow_tools=not forced)
        thought = text_of(response)
        uses = tool_uses_of(response)
        if forced or (not uses and user.exhausted):
            add_step(trace, "final_answer", thought, tokens=tokens_of(response))
            return {"answer": thought, "trace": trace}
        messages.append(assistant_message(response))
        if uses:
            results = []
            first = True
            for use in uses:
                if len(trace) >= MAX_STEPS - 1:
                    result = {"error": "step_limit"}
                else:
                    result = call_tool(tools, use.name, use.input)
                    add_step(trace, "tool_call", json.dumps(result),
                             thought=thought if first else None, tool=use.name,
                             args=use.input, tokens=tokens_of(response) if first else None)
                    first = False
                results.append(tool_result(use.id, result))
            messages.append({"role": "user", "content": results})
        else:
            reply = user.respond(thought)
            add_step(trace, "user_message", reply, thought=thought, tokens=tokens_of(response))
            messages.append(user_message(reply))


# =========================================================================
# Entry point. Do not edit below this line.
# =========================================================================


def run(
    task: dict[str, Any],
    policy: str = "react",
    user: Any = None,
    env: RetailEnv | None = None,
    client: Any = None,
    injector: Any = None,
) -> dict[str, Any]:
    """
    Run one task and return {"answer": str, "trace": [...]}.

    The tests, the autograder and run_live.py all call this function.
    """
    if env is None:
        env = RetailEnv()

    tools = build_tools(env)
    if injector is not None:
        tools = injector.wrap(tools)

    if user is None:
        from harness.scripted_user import ScriptedUser

        user = ScriptedUser.from_task(task)
    if client is None:
        import anthropic  # only needed for the optional live mode

        client = anthropic.Anthropic()

    if policy == "greedy":
        return run_greedy(user, client, tools)
    if policy == "react":
        return run_react(user, client, tools)
    raise ValueError(f"unknown policy: {policy!r}")
