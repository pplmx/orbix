// Package chat renders a conversation with a model's own chat template.
//
// A checkpoint's chat format is part of the model, not a presentation choice. Qwen2 was
// trained on "<|im_start|>user" turns and Llama 3 on "<|start_header_id|>" headers; a
// neutral transcript the model has never seen moves it off its training distribution,
// and the damage is quiet -- the model answers, badly, from a prompt it does not
// recognise. GGUF carries the format as a Jinja2 string under
// tokenizer.chat_template, so reading it is the difference between serving the model
// that was trained and serving something adjacent to it.
//
// This package is not a Jinja implementation. It evaluates a subset chosen from what
// published templates actually use:
//
//   - {% if %} / {% elif %} / {% else %} / {% endif %} with ==, !=, <, >, <=, >=, not, and,
//     or, in, and seven is-tests: defined, none, mapping, iterable, string, true and false.
//     The four ordering operators compare numbers numerically and text lexically, which is
//     Python 3's rule; Qwen3's template is what needed them (`{% if start_pos < 0 %}`), and
//     before them the parser stopped at the "<" and refused the whole template rather than
//     that one comparison.
//     `is not` negates four of the seven -- none, true, false and defined -- and rejects the
//     other three at parse time with a message listing the four it takes. That is the state
//     rather than a rule: each negation was added when a template needed it, and no template
//     has yet written `is not mapping`, `is not iterable` or `is not string`. Writing
//     `not (x is mapping)` works today for those three, so the gap costs a spelling, not a
//     capability.
//
//   - {% for %}, whose header may carry a filter and may bind two names. The filter runs before
//     the body sees the items, and it is not the ternary form: Mistral writes
//     `{% for key, val in tool.items() if key != "return" %}`, where a refused filter would
//     have cost the whole template. Two names unpack a two-element sequence, which is what a
//     mapping's items() yields and what nothing else in the corpus produces; three names are
//     refused. The loop object carries loop.index0, loop.index, loop.first, loop.last,
//     loop.length, loop.revindex and loop.revindex0; a field of it that is not one of those
//     reads as empty rather than failing, which the last paragraph of this file explains.
//
//   - {% set %}, including assigning to a name another statement reads. Scoping follows
//     Jinja2: a for body is a frame of its own, so an assignment there does not escape the loop
//     and each iteration starts fresh, while an if body is not a frame and one there survives.
//     The distinction is not decoration -- Qwen2.5's tool-call branch rebinds its loop variable
//     with {% set tool_call = tool_call.function %}, and a rule that wrote to the outermost frame
//     made every call render with an empty name.
//
//   - namespace(...), the one piece of mutable state: {% set ns = namespace(x=1) %} binds a bag
//     and {% set ns.x = ... %} writes through it, so a value assigned inside a for body outlives
//     that body's frame. Qwen3 and DeepSeek-R1 both carry state out of a loop this way, which a
//     plain set there cannot do. Its fields start from the keyword arguments it is called with;
//     the bag itself renders as nothing, and printing it is refused rather than emitting Go's
//     map formatting.
//
//   - {{ expression }} with string and variable operands, +, - subtraction and % modulo between
//     integers, and eight filters: trim, tojson, length, first, last, list, string and
//     selectattr. first and last answer none for an empty sequence rather than failing -- Qwen3's
//     template writes `content.split('</think>')|last` on a reply that may not contain the
//     marker at all. selectattr is what Mistral's published templates use to pick the turns they
//     render, `messages|selectattr("role", "equalto", "user")|list`, and without it those
//     templates did not parse at all. Its test argument takes boolean, equalto (also spelled eq
//     or sameas), defined and none -- not the set `is` accepts; the one-argument form tests the
//     field's truth, which is Jinja2 defaulting the test to boolean. + adds two integers and joins anything
//     else as text, which is Jinja2's behaviour for the first and a divergence for the second:
//     {{ 1 + 2 }} is "3" on both, while {{ "a" + 1 }} is "a1" here and a TypeError there. Whether
//     a value is a number is decided from its text, so {{ "5" + 1 }} is "6" here and a TypeError
//     in Jinja2 -- the difference only shows for a quoted digit string. The sum is not optional --
//     Qwen2.5's tool branch subscripts messages[loop.index0 + 1] -- and the join is what every
//     template in the corpus writes, a marker concatenated with a field.
//
//     A pair whose sum exceeds int64 is joined rather than refused, because + already has a
//     documented non-numeric reading and wrapping is the one answer that cannot be noticed.
//     MaxInt64 plus 1 renders "92233720368547758071", and MinInt64 plus -1 renders
//     "-9223372036854775808-1". Subtraction refuses the same overflow instead, having no second
//     reading, and the two operators disagreeing is the price of that. It is reachable from a
//     request -- a message whose content is a long integer -- so the shape is recorded here
//     rather than left to be discovered from a prompt that came out wrong.
//
//   - Slices of a sequence or a string, in the forms Python writes: [n:], [:n], [a:b], and a
//     step as [a:b:c]. The step is not decoration -- Qwen3 0.6B's released template opens with
//     {% for message in messages[::-1] %} to walk a conversation backwards for the last real
//     user turn, and without it the whole template was refused rather than that branch
//     mis-rendering. A negative step also needs its own absent-bound rules: the missing start
//     is the last element rather than 0, so the forward [start:end] arithmetic cannot be reused,
//     and reusing it was the first attempt (it rendered an empty loop). A zero step is refused
//     because Python raises ValueError there.
//
//   - The string methods strip, lstrip, rstrip and split, with Python's character-set argument
//     rule for the first three ('xyhixy'.strip('xy') is "hi", not "hixy"), and startswith and
//     endswith. The predicates guard Qwen3 0.6B's tool-response branch. Python also accepts a
//     tuple of prefixes there; this package has no tuple type and no published template passes
//     one, so a second argument is refused rather than silently compared against the first.
//
//   - items(), the one method that is not about text: on a mapping it yields one two-element
//     sequence per field, which is what a two-name for header unpacks. Mistral's templates walk
//     a tool's arguments that way. The pairs come out sorted by key, because Go's map order is
//     not stable and a prompt has to be reproducible; Python iterates in insertion order, which
//     no template can tell apart from any other fixed order.
//
//   - raise_exception, the one global implemented: its semantics are to abort with the message
//     the template wrote. Gemma's template uses it to reject a system role and a conversation
//     that does not alternate, and reporting "no function is implemented" instead would hide the
//     sentence saying what is wrong with the conversation.
//
//   - "x is string", alongside the is tests above, because Gemma 3's template uses it to tell a
//     plain content string from the multimodal list of parts. "x is iterable" answers True only
//     for a list, which is narrower than Jinja2 (where a string and a dict count too) and is what
//     the two real templates that use it depend on: Llama 3.2 writes
//     `content is mapping or content is iterable` to mean "encode this as JSON", and a string
//     matching there would come out quoted. "x is none" answers True for the none literal and for
//     a missing field, and False for the empty string -- Jinja2's rule too, and the two are easy
//     to conflate because both render as nothing.
//
//   - "a if cond else b", Jinja's inline conditional, which Gemma 3 writes inside parentheses to
//     emit its system prefix on the first turn only. The shorter "a if cond" yields an undefined
//     value in Jinja2 and is reported rather than guessed at, because no published template
//     relies on an undefined result and a guessed one would render a prompt nobody wrote.
//
//   - whitespace control ({%- and -%}), which templates use to keep output tight.
//
//   - the variables a caller passes in Inputs.Variables, which is how a checkpoint's own
//     switches reach its template: Qwen3 branches on enable_thinking, and a name nobody binds
//     takes the else branch without saying so. The values are what a JSON body carries, and
//     they render as Jinja2 would render what json.loads makes of the same bytes -- including
//     the detail that an integer prints "3" while a fraction prints "2.5", which this package
//     decides from the value because encoding/json hands it a float64 for both. Template.Reads
//     answers whether a name is read anywhere in the tree, so a caller can refuse a variable
//     that would do nothing.
//
//     A number in Inputs.Variables reaches tojson as a JSON number, not a quoted string, which
//     is what json.dumps does: {{ n|tojson }} is 5 for a body that sent 5. It used to be "5" with
//     the quotes, because isNumber was set only for an integer written in a template and a
//     caller's value carried no such mark -- so a template round-tripping a value through tojson
//     changed its JSON type. A non-finite float keeps its quotes, since JSON has no spelling for
//     NaN or an infinity.
//
// Anything outside that set makes Parse report an error naming the construct it does
// not understand. That is the important property: a partial evaluator that quietly
// emitted half a template would produce a prompt that looks plausible and is wrong,
// which is exactly the failure mode this package exists to remove. Callers fall back to
// a neutral transcript when a template cannot be parsed, so an unsupported checkpoint
// degrades to the old behaviour rather than to a broken prompt.
//
// The is-tests cover seven of Jinja2's, and two of the seven answer differently from it:
// iterable and none. "is mapping" and "is string" agree, and so do "is true" and "is false" --
// those ask whether a value *is* the boolean, which is narrower than a truth test: `1 is true`
// is False on both sides. "is defined" is Jinja2's own name test and agrees too. A dict and a string are both iterable in Jinja2;
// here only a sequence is, because that is the only thing {% for %} can walk. And an absent field
// reads as empty rather than as Undefined, so `field is none` is true here where Jinja2 says
// false. The answers are pinned by tests rather than left to drift, and jinja_diff.py compares
// the ones that agree against the reference while asserting the divergent pair produces its
// documented answer.
//
// The difference is not dormant: llama 3.2's template guards a tool message with
// `message.content is mapping or message.content is iterable`, and message.content is a
// string. Jinja2 takes the first branch and emits {{ content | tojson }}, which quotes it;
// here the guard is false and the content is printed as it stands. For a tool message carrying
// JSON -- the case the branch exists for -- printing it unquoted is the more useful answer, so
// this reading is preferable to Jinja2's even though it was arrived at by a rule about
// sequences rather than by intent. Published templates do rely on all three tests, so this
// divergence is reachable: llama 3.2's file in testdata takes the other branch.
//
// One gap in that guarantee is worth stating. A field read from a mapping that is not
// there evaluates to empty rather than to an error, because templates disagree about how
// to ask: Qwen2 writes `not message.tool_calls` and Llama 3 writes `'tool_calls' in
// message`, and both mean "no tool calls" only if a missing field is empty *and* absent.
// The rule is right for message fields and it also covers the loop object, so
// `{{ loop.depth }}` -- a Jinja field this package does not implement -- renders as the
// empty string instead of failing. The loop fields that do exist are the seven listed
// above; a template using another one produces output one token short rather than an
// error, which is the failure mode the paragraph above promises not to have. It has not
// come up in a published template yet, which is why it is documented rather than fixed:
// rejecting unknown loop fields specifically would mean the loop object is validated
// while message mappings are not.
//
// The evaluation is deliberately eager and side-effect free: rendering walks the parsed
// tree once, with no user-visible state and no loop construct beyond for. There is no while,
// so no template can fail to terminate on its own.
//
// Cost is a separate question from termination, and the two do not share a bound. Being
// proportional to the template size would make a malformed template harmless, but nesting is
// multiplicative rather than additive. Measured over a list of 8 messages: 5 nested for bodies
// took 53ms, 6 took 389ms, 7 took 2.6s from a 246-byte template, and 10 still had not returned
// after 10 seconds. A template is model-file content, so the depth is a property of the file an
// operator chose to serve rather than of a request.
//
// What a request can influence is the list length, and only through a template that already
// nests: the published templates here sit at depth 1, where cost stays linear in the message
// count. A server that must not be slowed by its own checkpoint needs the render to be bounded
// rather than the recursion to be forbidden, and that is what maxRenderNodes does -- it stops
// the exponential shape in milliseconds rather than seconds, far above anything a real
// template reaches (a 40-message conversation over a single-level loop evaluates about 200
// nodes; the budget is 100,000). maxRenderBytes is the second line of defence, for a template
// that stays within the node count and still emits something enormous.
//
// The budget counts loop iterations as well as nodes, and it has to. A body with no nodes
// charges nothing per node, so `{% for x in s|list %}{% endfor %}` over a long string once ran
// as long as the string was long for a reading of one node -- and a string is request
// controlled too, through Inputs.Variables. What bounds a request's reach is therefore the
// iteration count, not only the message count: the budget is a bound on work, so the thing
// that repeats is what it has to count.
package chat
