package chat

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// value is a renderable value: text, a list, or a message-like map.
//
// The set is deliberately small. Every published chat template works with strings,
// booleans, message dictionaries, and lists of messages; anything richer belongs to a
// real template engine, which this package is not.
type value struct {
	// text is the string form, used for output and concatenation.
	text string
	// list holds the elements of a sequence value.
	list []value
	// fields holds a message dictionary's keys.
	fields map[string]value
	// isBool distinguishes a boolean from the string "true", which matters because
	// the template compares `x == true` and tests bare conditions.
	isBool  bool
	boolean bool
	// isList marks a sequence even when empty, so `for` can tell [] from a string.
	isList bool
	// isNone marks the none literal. Empty text is not enough: Jinja2 renders none as "" but
	// `none is none` is True while `"" is none` is False.
	isNone bool
	// isNumber marks an integer, so the is tests can answer the way Jinja2 does for a number.
	isNumber bool
	// isMap marks a dictionary, so attribute access on a missing key errors rather
	// than silently yielding the empty string.
	isMap bool
	// isRawJSON marks text that is already JSON, so tojson emits it unquoted.
	isRawJSON bool
	// isNamespace marks the mutable bag namespace() returns. It renders as nothing and is only
	// reachable through attribute reads and `{% set ns.field = ... %}`, so the flag is what
	// keeps an ordinary map from being written through by mistake.
	isNamespace bool
}

// strValue wraps a string.
func strValue(s string) value { return value{text: s} }

// boolValue wraps a boolean.
func boolValue(b bool) value { return value{isBool: true, boolean: b, text: strconv.FormatBool(b)} }

// listValue wraps a sequence.
func listValue(items []value) value { return value{list: items, isList: true} }

// print renders the value the way Jinja2 prints it: a bare boolean is "True" or "False".
//
// This differs from the JSON spelling in text, and the difference is observable. A template
// that writes "{{ loop.first }}" gets "True", while "{{ loop.first|tojson }}" gets "true" --
// Jinja2 uses Python's repr for the first and JSON for the second. The text field holds the
// JSON spelling because tojson and the type comparisons read it; output goes through here.
func (v value) print() string {
	if v.isBool && v.boolean {
		return "True"
	}
	if v.isBool {
		return "False"
	}
	return v.text
}

// printErr renders a value to output, reporting the shapes this package cannot print rather
// than emitting nothing for them.
//
// A dict prints in Jinja2 as Python's repr -- "{'role': 'user'}" -- which has no use in a
// chat prompt and is not implemented here. Emitting the empty string instead would be the
// quiet half-rendering the package exists to avoid, so it is an error: a template that does
// this is not one this subset supports, and the caller's fallback is better than a prompt
// with a hole in it.
func (v value) printErr() (string, error) {
	if v.isMap || v.isList {
		return "", fmt.Errorf("chat: cannot print a %s directly; a template that does is "+
			"outside the supported subset", v.shapeName())
	}
	return v.print(), nil
}

// shapeName names a value's container shape for an error message.
//
// The final "value" is unreachable from the one caller: printErr only asks after checking
// isMap || isList, and a value that is neither is printed rather than refused. It stays as the
// answer for "a shape with no name" instead of being deleted, because the switch has to return
// something and an empty string in an error message reads like a formatting bug. Not worth a
// test: there is no input that produces it.
// receiverShape names a method call's receiver for its refusal message.
//
// It is shapeName plus the one case shapeName does not cover: a string method on none is refused
// here and should say "none", not "value". Kept separate rather than folded into shapeName because
// shapeName is also printErr's, and printErr only asks after ruling out isMap || isList -- so
// "value" is already the right word there.
// sameOrderShape reports whether two operands may be ordered against each other.
//
// Two numbers and two strings may; every other pair is refused, which is Python 3's rule and
// what jinja2 does. The test is on shape, not on a single flag: comparing the number flags alone
// let a string be ordered against a null, a boolean, a mapping and a sequence, all of which
// answered by comparing text against the empty string.
func sameOrderShape(a, b value) bool {
	// A boolean orders against a number because Python's bool is an int subclass: `True < 5` is
	// True there, and refusing the pair would be stricter than the reference. Measured against
	// jinja2 3.1.6 -- `b < n` is True, `n < b` is False. It does not order against a string or a
	// null, which the text arm below and the fallthrough already cover.
	numeric := func(v value) bool { return v.isNumber || v.isBool }
	if numeric(a) && numeric(b) {
		return true
	}
	return isPlainText(a) && isPlainText(b)
}

// isPlainText reports whether v is a string: not a number, container, boolean or null.
func isPlainText(v value) bool {
	return !v.isNumber && !v.isList && !v.isMap && !v.isBool && !v.isNone
}

// orderShape names an operand for an ordering refusal.
//
// receiverShape is for method and filter receivers, where "value" covers anything that is not a
// container -- correct there, because the message's point is that the receiver is not a string.
// Here the whole message is about the two sides differing, so a string has to be named as one:
// "cannot order a number against a value" leaves the reader unsure which side was the problem.
func orderShape(v value) string {
	if v.isNumber || v.isBool || v.isNone || v.isList || v.isMap {
		return "a " + receiverShape(v)
	}
	return "a string"
}

func receiverShape(v value) string {
	if v.isNone {
		return "none"
	}
	if v.isBool {
		return "boolean"
	}
	return v.shapeName()
}

func (v value) shapeName() string {
	switch {
	case v.isMap:
		return "mapping"
	case v.isList:
		return "sequence"
	case v.isNumber:
		// Named so a refusal can say what the receiver was. "called on a value, not a string"
		// is true of everything and tells a reader nothing about what to change.
		return "number"
	}
	return "value"
}

// truthy reports whether a value counts as true in a condition.
//
// Jinja's rule: an empty string, an empty list, and a false boolean are false; a
// non-empty anything is true. Getting this wrong turns `{% if messages %}` into an
// always-true branch.
func (v value) truthy() bool {
	if v.isBool {
		return v.boolean
	}
	if v.isList {
		return len(v.list) > 0
	}
	// A mapping is truthy when it has fields, which is Python's rule for a dict and what jinja2
	// does. Without this the test fell to the text arm, and a mapping's text is empty -- so
	// `{% if not m %}` answered T for a non-empty dict. The matrix found it: the same shape as
	// length and list, which each needed their own mapping arm.
	if v.isMap {
		return len(v.fields) > 0
	}
	return v.text != ""
}

// scope is a variable environment with one level of nesting per loop body.
//
// Reading walks inward, so the loop variable shadows an outer name of the same kind.
//
// Assignments write to the innermost frame, which follows Jinja 3.1: a for body is a scope, so
// an assignment there does not escape it, and an if body is not a scope, so one there does. Each
// iteration gets a fresh frame (renderNodes calls child per item), so a set in iteration 1 is not
// visible in iteration 2 -- measured against jinja2 3.1.6.
//
// This used to write to the outermost frame instead, and the comment here described that as a
// recorded disagreement that no template depended on. The second half stopped being true when the
// real Qwen2.5 template arrived: its tool-call branch does
//
//	{%- for tool_call in message.tool_calls %}{%- if tool_call.function is defined %}
//	    {%- set tool_call = tool_call.function %}{%- endif %}
//	    {{- tool_call.name }} …
//
// and under the old rule that set wrote past the loop frame, so the template read the *outer*
// dict's name -- empty for a call that carries only function.name -- and the prompt lost every
// tool call. TestQwen2ToolConversationMatchesJinja2 fails on the old rule and
// TestSetIsScopedToTheLoopBody pins the new one, both against values measured from jinja2 3.1.6.
type scope struct {
	vars   map[string]value
	parent *scope
	// budget is the work allowance this render started with, shared by every frame under it.
	// It lives here rather than on the renderer because the work it bounds is done by the
	// evaluator too: a filter, an `in` test and a loop's own header each walk a sequence, and
	// none of them has a renderer to ask.
	budget *renderBudget
}

// newScope returns a root scope holding the render inputs.
//
// The budget's allowance is one pass over those inputs. Every name the caller bound is measured
// once -- see value.elements -- so a render may read the whole request, and is stopped when it
// reads it again and again.
func newScope(vars map[string]value) *scope {
	allowance := 0
	for _, v := range vars {
		allowance += v.elements()
	}
	return &scope{vars: vars, budget: &renderBudget{allowance: allowance}}
}

// elements is how many steps traversing v once would cost.
//
// A string counts its runes, because the constructs that traverse a string do exactly that: the
// list filter makes one value per rune and split makes one per part. Counting a string as one
// step refused `{{ content|list }}` over a legitimate 190 KiB message, and counting it as zero
// would make that filter free.
//
// Nested containers are counted recursively, since a sequence of mappings is traversed per field
// by the filters that walk it.
//
// The depth bound is a second line of defence and nothing more, which is why it has no test.
// A cyclic value cannot reach this walk: newScope measures the names Render has just built, and
// every container in that map came through variableValue, which refuses to build a cyclic value
// at all (TestCyclicValuesTerminate's caller-variable case). A template's own namespace can be
// cyclic, but namespaces are bound by {% set %} into the render's scopes and never into the
// vars map newScope sees.
//
// So the branch is unreachable from either entry point today. It is kept because the day a third
// entry point appears -- or variableValue's bound moves -- this walk would be the one that dies
// silently with a stack overflow, and the cost of keeping it is one comparison per level.
func (v value) elements() int { return v.elementsAt(0) }

// elementsAt is elements with a depth bound.
func (v value) elementsAt(depth int) int {
	if depth > maxValueDepth {
		return 1
	}
	n := 1
	n += utf8.RuneCountInString(v.text)
	for _, item := range v.list {
		n += item.elementsAt(depth + 1)
	}
	for _, field := range v.fields {
		n += field.elementsAt(depth + 1)
	}
	return n
}

// lookup finds a name, walking outward.
func (s *scope) lookup(name string) (value, bool) {
	for cur := s; cur != nil; cur = cur.parent {
		if v, ok := cur.vars[name]; ok {
			return v, true
		}
	}
	return value{}, false
}

// assign writes a name to the innermost frame, which is how a for body scopes its own sets.
func (s *scope) assign(name string, v value) { s.vars[name] = v }

// assignAttr writes one field of a namespace, which is what `{% set ns.x = ... %}` does.
//
// The bag is shared rather than copied, so the write is visible wherever the variable is. That
// is the difference between this and an ordinary set, and the reason the construct exists: a
// `{% set %}` inside a for body binds in that body's frame and vanishes with it, while a
// namespace field survives the loop.
//
// The name has to resolve to a namespace. Falling back to a plain assign would make
// `{% set ns.x = 1 %}` on an undefined `ns` silently create nothing the template can read,
// which is the class of failure that produces a prompt that looks right and is not.
func (r *renderer) assignAttr(sc *scope, name, attr string, v value) error {
	target, ok := sc.lookup(name)
	if !ok {
		return fmt.Errorf("chat: {%% set %s.%s %%} but %q is not defined", name, attr, name)
	}
	if !target.isNamespace {
		return fmt.Errorf("chat: {%% set %s.%s %%} but %q is not a namespace", name, attr, name)
	}
	target.fields[attr] = v
	return nil
}

// child returns a nested scope for a loop iteration.
func (s *scope) child() *scope {
	return &scope{vars: map[string]value{}, parent: s, budget: s.budget}
}

// renderer walks a node tree, accumulating output.
type renderer struct {
	buf strings.Builder
	// budget is the shared work allowance, so a template whose nesting makes the work
	// exponential stops before it allocates rather than after. See maxRenderNodes.
	budget *renderBudget
}

// maxRenderNodes bounds the steps one render may take.
//
// The output bound alone is not enough: reaching it costs the work that produced it.
// Measured over 8 messages on a template nesting for-loops, the output multiplied by the
// message count per level, so six levels took 420ms to produce 256 KiB and eight took 17.4s
// to produce 16 MiB -- and a render that stops *at* the byte bound has already done all
// that work. Counting evaluations catches the same shape in milliseconds.
//
// A step is a node run, one iteration of a for loop, one element visited by a walk. The two
// beyond the node count are needed because the budget has to bound *repetition* and the node
// count does not see it: a body with no nodes charges nothing however many times it runs.
// Measured through that hole, a 190 KiB prompt -- what a 4096-position model accepts at the
// body bound's 48 bytes per position -- spent two nested empty loops and had not returned
// after twenty seconds with the count at 2.
//
// What a step must not be is a unit of size. A walk over a long operand is charged by the
// element and not by the byte, so a legitimate prompt is not refused for being big: `'x' in
// content` over a 512 KiB message costs one element, because the haystack is one value. The
// first version of the walk charges charged by length, and a single substring test over a
// 190 KiB message was refused -- a regression, caught by asking what a legitimate large
// request looks like rather than only what an attack does.
//
// The budget is generous against real templates: the published ones nest one level, so an
// eight-message conversation evaluates on the order of a hundred nodes. A hundred thousand
// leaves three orders of magnitude of headroom while cutting the exponential case off
// long before it becomes visible.
const maxRenderNodes = 100_000

// maxRenderBytes bounds one render's output, as a second line of defence.
//
// The node budget above stops the exponential shape; this one stops a template that stays
// within the node count and still emits something enormous -- a single tojson of a large
// value, say. 16 MiB is far above any prompt a model could attend to (the largest context
// this engine documents is 128k positions, and the request body bound allows 48 bytes per
// position, so about 6 MiB) and far below what a runaway render reaches. The error is
// reported rather than the output truncated: a truncated prompt still looks like a prompt,
// and the model would answer the wrong question.
const maxRenderBytes = 16 << 20

// errRenderTooLarge marks a render that exceeded its size or work budget.
//
// It names the bound, not the message count: the count is the caller's, and it tells a
// template author nothing about which construct multiplied.
var errRenderTooLarge = errors.New("chat: rendered prompt exceeds the renderer's bound")

// charge counts one evaluation, failing once the render has done more than maxRenderNodes
// of them.
func (r *renderer) charge() error {
	return r.budget.spend(1)
}

// renderBudget is the work allowance one render shares between the renderer and the evaluator.
//
// It is a counter rather than a deadline: a deadline would make the bound depend on how loaded
// the host is, so the same prompt would be refused on a busy machine and served on an idle one.
// Counting is deterministic, which is what lets a test assert a refusal at all.
//
// The unit is one step, deliberately coarse: a node evaluation, a loop iteration, one element
// visited by a filter or an `in` test.
//
// The allowance is maxRenderNodes *plus one pass over the input*, and that addition is the whole
// design. A fixed step count cannot tell two templates apart that visit the same number of
// elements: a legitimate 190 KiB message read once, and a 200-element loop that reads the same
// message once per iteration. The first is what a large prompt is; the second is the attack. What
// separates them is not the elements, it is how many times the input is traversed -- so the
// allowance is one traversal, and repetition spends the fixed part.
type renderBudget struct {
	spent     int
	allowance int
}

// maxSteps is the most this render may spend: the fixed repetition allowance plus one pass over
// everything the caller bound.
func (b *renderBudget) maxSteps() int { return maxRenderNodes + b.allowance }

// spend charges n steps, failing once the render has spent more than its allowance.
func (b *renderBudget) spend(n int) error {
	if b == nil {
		return nil
	}
	b.spent += n
	if b.spent > b.maxSteps() {
		return fmt.Errorf("%w (more than %d steps)", errRenderTooLarge, b.maxSteps())
	}
	return nil
}

// write appends to the buffer, failing once the render has produced more than
// maxRenderBytes.
//
// Every write goes through here rather than calling buf.WriteString directly, so a new
// node type cannot grow the output past the bound by forgetting the check.
func (r *renderer) write(s string) error {
	if r.buf.Len()+len(s) > maxRenderBytes {
		return fmt.Errorf("%w (%d bytes)", errRenderTooLarge, maxRenderBytes)
	}
	r.buf.WriteString(s)
	return nil
}

// renderNodes runs each node in order.
func (r *renderer) renderNodes(nodes []node, sc *scope) error {
	for _, n := range nodes {
		if err := r.renderNode(n, sc); err != nil {
			return err
		}
	}
	return nil
}

// undefinedVarError reports a name that is not bound. It is a type rather than a formatted
// string so a condition can recognise it without matching on message text.
type undefinedVarError struct{ name string }

func (e undefinedVarError) Error() string {
	return fmt.Sprintf("chat: undefined variable %q", e.name)
}

// evalCond evaluates a condition, where an unbound name is false rather than an error.
//
// Templates branch on `{% if tools %}` without first testing `tools is defined`, and Jinja
// treats an undefined name as false in that position. The distinction is only for
// conditions: `{{ nope }}` in output still fails, because there is nothing to print and the
// caller can fall back to a neutral transcript instead of sending a prompt with a hole in it.
func evalCond(e expr, sc *scope) (value, error) {
	v, err := evalExpr(e, sc)
	if err == nil {
		return v, nil
	}
	// Only an unbound name is absorbed. Any other failure -- a non-sequence in a for, a
	// field read from a non-mapping -- is a defect in the template and must surface.
	var missing undefinedVarError
	if errors.As(err, &missing) {
		return value{}, nil
	}
	return value{}, err
}

// renderNode runs one node.
//
// The evaluation is charged before the work, so a template that multiplies itself is
// stopped by the count rather than by an allocation it has already made.
func (r *renderer) renderNode(n node, sc *scope) error {
	if err := r.charge(); err != nil {
		return err
	}
	switch t := n.(type) {
	case textNode:
		return r.write(t.text)
	case exprNode:
		v, err := evalExpr(t.expr, sc)
		if err != nil {
			return err
		}
		out, err := v.printErr()
		if err != nil {
			return err
		}
		return r.write(out)
	case setNode:
		v, err := evalExpr(t.expr, sc)
		if err != nil {
			return err
		}
		if t.attr != "" {
			// Assignment through a namespace. The variable holds a mutable bag, so writing a
			// field is visible to every scope that can still see the variable -- which is the
			// whole point of the construct, and why it is not a plain assign.
			if err := r.assignAttr(sc, t.name, t.attr, v); err != nil {
				return err
			}
			return nil
		}
		sc.assign(t.name, v)
		return nil
	case ifNode:
		for _, br := range t.branches {
			v, err := evalCond(br.cond, sc)
			if err != nil {
				return err
			}
			if v.truthy() {
				return r.renderNodes(br.body, sc)
			}
		}
		if t.hasElse {
			return r.renderNodes(t.elseBody, sc)
		}
		return nil
	case forNode:
		return r.renderFor(t, sc)
	default:
		return fmt.Errorf("chat: internal error: unknown node %T", n)
	}
}

// renderFor runs one {% for %} node: the header's filter, then the body once per kept item.
//
// The header's filter is evaluated before binding, so a filtered-out item never reaches the body
// and `loop.length` counts only what is rendered -- which is what Jinja2 does.
//
// Both walks charge, and they charge separately. The filter costs one charge per item examined,
// and the body one per item rendered; without the first, a filter that rejects everything walks a
// long sequence for free, because the second walk then has nothing to iterate. Without the second,
// a body with no nodes charges nothing however many times it runs. See maxRenderNodes.
func (r *renderer) renderFor(t forNode, sc *scope) error {
	seq, err := evalExpr(t.iter, sc)
	if err != nil {
		return err
	}
	if !seq.isList {
		// The header is reproduced as written. It reported only names[0], so
		// `{% for key, val in tool %}` on a non-sequence said "for key in ..." -- one word
		// short of what the template says, and the missing word is the one a reader would
		// search for. strings.Join rather than a second format string keeps the one-name case
		// byte-identical to what it was.
		return fmt.Errorf("chat: {%% for %s in ... %%} iterates a non-sequence",
			strings.Join(t.names, ", "))
	}
	items := seq.list
	if t.filter != nil {
		kept := make([]value, 0, len(items))
		for _, item := range items {
			if err := r.charge(); err != nil {
				return err
			}
			bound, err := bindForNames(sc, t.names, item)
			if err != nil {
				return err
			}
			okv, err := evalCond(t.filter, bound)
			if err != nil {
				return err
			}
			if okv.truthy() {
				kept = append(kept, item)
			}
		}
		items = kept
	}
	for i, item := range items {
		if err := r.charge(); err != nil {
			return err
		}
		inner, err := bindForNames(sc, t.names, item)
		if err != nil {
			return err
		}
		inner.vars["loop"] = loopValue(i, len(items))
		if err := r.renderNodes(t.body, inner); err != nil {
			return err
		}
	}
	return nil
}

// bindForNames makes a child scope with the loop's names bound to one item.
//
// With one name the item is bound as-is. With two, the item has to be a two-element sequence and
// its halves are bound in order -- that is what a mapping's items() yields, and what Mistral's
// `{% for key, val in tool.items() %}` unpacks. Unpacking a non-pair is refused with both the shape
// it got and the names it was asked to fill, because the alternative is binding the first name to
// something the template then prints as a whole tuple.
func bindForNames(sc *scope, names []string, item value) (*scope, error) {
	inner := sc.child()
	if len(names) == 1 {
		inner.vars[names[0]] = item
		return inner, nil
	}
	if !item.isList || len(item.list) != 2 {
		return nil, fmt.Errorf("chat: for %s, %s in ... unpacks a two-element sequence, but the "+
			"item is not one", names[0], names[1])
	}
	inner.vars[names[0]] = item.list[0]
	inner.vars[names[1]] = item.list[1]
	return inner, nil
}

// loopValue builds the loop object for one iteration.
func loopValue(i, n int) value {
	// The four counters are numbers, not digit strings. Jinja2's loop.index0 is an int, and
	// llama3's template compares it to an integer literal -- `{% if loop.index0 == 0 %}` decides
	// whether to emit the BOS token. Built with strValue they compared equal only as long as
	// equality was textual; once a number stopped equalling a string, that comparison turned
	// False and the BOS token silently vanished from every llama3 prompt.
	//
	// Measured: the llama3 render lost "<|begin_of_text|>" until these were marked.
	fields := map[string]value{
		"index0": numberValue(strconv.Itoa(i)),
		"index":  numberValue(strconv.Itoa(i + 1)),
		"first":  boolValue(i == 0),
		"last":   boolValue(i == n-1),
		"length": numberValue(strconv.Itoa(n)),
		// Counting down is what "how many remain" means in Jinja, and the two are what
		// templates reach for when a separator depends on the position. Checked against
		// jinja2 3.1.6 with two items: revindex is "21" and revindex0 is "10".
		"revindex":  numberValue(strconv.Itoa(n - i)),
		"revindex0": numberValue(strconv.Itoa(n - i - 1)),
	}
	return value{fields: fields, isMap: true}
}

// evalExpr computes an expression's value.
func evalExpr(e expr, sc *scope) (value, error) {
	switch t := e.(type) {
	case litExpr:
		v := strValue(t.val)
		v.isNone = t.isNone
		v.isNumber = t.isNumber
		return v, nil
	case boolLitExpr:
		return boolValue(t.val), nil
	case varExpr:
		v, ok := sc.lookup(t.name)
		if !ok {
			return value{}, undefinedVarError(t)
		}
		return v, nil
	case callExpr:
		// raise_exception is the one global implemented, because its semantics are to abort with
		// the message the template wrote. Gemma's template uses it to reject a system role and a
		// conversation that does not alternate, and Jinja's own behaviour is to raise -- so
		// reporting "no function is implemented" would hide the sentence that says what is wrong
		// with the conversation and leave an operator reading a fallback with no reason.
		if t.name == "raise_exception" {
			msg := "the template raised an exception"
			if len(t.args) > 0 {
				arg, err := evalExpr(t.args[0], sc)
				if err != nil {
					return value{}, err
				}
				msg = strings.TrimSpace(arg.text)
			}
			return value{}, fmt.Errorf("chat: template raised: %s", msg)
		}
		// A method call dispatches on its receiver. Only the string methods the targeted
		// templates use are implemented, and each mirrors Python's own semantics for the
		// argument it takes -- trim characters, not a substring, which is `strip("\n")`.
		if t.recv != nil {
			recv, err := evalExpr(t.recv, sc)
			if err != nil {
				return value{}, err
			}
			return evalStringMethod(t, recv, sc)
		}
		// namespace() builds the mutable bag `{% set ns.field = ... %}` writes through. Qwen3's
		// template uses it to carry state out of a for body, which a plain set there cannot do
		// because the body is its own frame.
		//
		// The fields start at whatever the keyword arguments evaluate to, and the bag itself
		// renders as nothing -- reading it directly is a template bug, and printing an empty
		// string is what Jinja2 does with it.
		if t.name == "namespace" {
			if len(t.args) > 0 {
				return value{}, fmt.Errorf("chat: namespace() takes keyword arguments only")
			}
			fields := make(map[string]value, len(t.kwNames))
			for i, name := range t.kwNames {
				v, err := evalExpr(t.kwArgs[i], sc)
				if err != nil {
					return value{}, err
				}
				fields[name] = v
			}
			return value{isNamespace: true, isMap: true, fields: fields}, nil
		}
		// Everything else is unimplemented. A template reaches this only if it does not guard
		// the call, and then the honest answer is an error rather than a fabricated value:
		// strftime_now in particular would otherwise put a wrong date in the system prompt.
		return value{}, fmt.Errorf("chat: call to %q: no function is implemented", t.name)
	case attrExpr:
		base, err := evalExpr(t.base, sc)
		if err != nil {
			return value{}, err
		}
		if !base.isMap {
			return value{}, fmt.Errorf("chat: field %q read from a non-mapping", t.name)
		}
		v, ok := base.fields[t.name]
		if !ok {
			// A field that is not there is empty, not an error. Templates disagree about
			// how to ask: Qwen2 writes `not message.tool_calls`, Llama 3 writes
			// `'tool_calls' in message`, and the second only means "no tool calls" if the
			// field is genuinely absent. Both read the same conversation, so a missing
			// field has to be empty for the first and absent for the second -- which is
			// what an empty value plus a key test give.
			//
			// isNone is set because that is what the value is: `message.nosuchfield is none`
			// is True in Jinja2, while `"" is none` is False. Rendering is unaffected --
			// both print nothing.
			return value{isNone: true}, nil
		}
		return v, nil
	case indexExpr:
		base, err := evalExpr(t.base, sc)
		if err != nil {
			return value{}, err
		}
		idx, err := evalExpr(t.index, sc)
		if err != nil {
			return value{}, err
		}
		// A bracket does two jobs: it indexes a sequence by integer and reads a
		// mapping by key. The operand decides which, which is why the dispatch is on
		// base rather than on the index's spelling.
		if base.isMap {
			v, ok := base.fields[idx.text]
			if !ok {
				return value{}, fmt.Errorf("chat: mapping has no field %q", idx.text)
			}
			return v, nil
		}
		i, convErr := strconv.Atoi(idx.text)
		if convErr != nil {
			return value{}, fmt.Errorf("chat: index %q is not a number", idx.text)
		}
		if !base.isList {
			return value{}, fmt.Errorf("chat: index applied to a non-sequence")
		}
		// A negative index counts from the end, which templates use to look at the
		// previous message.
		//
		// The refusal names the index the template wrote, not the converted one. This reported
		// the converted value until it was measured against Jinja2: `messages[-9]` on one
		// message said "index -8 outside a sequence of 1", and a template author reading that
		// has no -8 anywhere in their file to go and fix. Jinja2 says "list object has no
		// element -9". The two numbers are the same position, and only one of them can be
		// found by searching the template.
		written := i
		if i < 0 {
			i += len(base.list)
		}
		if i < 0 || i >= len(base.list) {
			return value{}, fmt.Errorf("chat: index %d outside a sequence of %d", written,
				len(base.list))
		}
		return base.list[i], nil
	case sliceExpr:
		base, err := evalExpr(t.base, sc)
		if err != nil {
			return value{}, err
		}
		// A slice applies to a sequence or to text. Qwen3's template slices a string
		// (`current_content[:tool_start_length]` to find the payload before the marker), where
		// Python slices characters; the string case returns text rather than a list so the
		// result can be concatenated the way the template does.
		if !base.isList {
			// A number and a null are not subscriptable either. The guard named mappings and
			// booleans only, so `n[0:2]` sliced the number's text and returned 5, and `z[0:1]`
			// returned the empty string -- where jinja2 raises "'int' object is not
			// subscriptable" and the same for NoneType. A slice of a number reads as if the
			// template were taking a substring of something, and "5" looks like a substring.
			if base.isMap || base.isBool || base.isNumber || base.isNone {
				return value{}, fmt.Errorf("chat: cannot take a slice of %s; only a sequence or "+
					"a string is subscriptable", orderShape(base))
			}
			runes := []rune(base.text)
			idx, err := sliceIndices(t, sc, len(runes))
			if err != nil {
				return value{}, err
			}
			out := make([]rune, len(idx))
			for i, j := range idx {
				out[i] = runes[j]
			}
			return strValue(string(out)), nil
		}
		idx, err := sliceIndices(t, sc, len(base.list))
		if err != nil {
			return value{}, err
		}
		out := make([]value, len(idx))
		for i, j := range idx {
			out[i] = base.list[j]
		}
		return value{list: out, isList: true}, nil
	case concatExpr:
		// Two integers add; every other combination is joined as text. See parseConcat for why
		// both shapes are needed: Qwen2.5's tool branch subscripts messages[loop.index0 + 1],
		// which is a sum, while every template in the corpus also writes marker + field, which
		// is a join.
		//
		// The fold is left to right over the accumulated value, so 1 + 2 + 3 is 6 and not "12"
		// then "123": each step decides on the running result rather than on the original
		// operands, which is what Python's own left-to-right evaluation does.
		return evalConcat(t.parts, sc)
	case arithExpr:
		left, err := evalExpr(t.left, sc)
		if err != nil {
			return value{}, err
		}
		right, err := evalExpr(t.right, sc)
		if err != nil {
			return value{}, err
		}
		return evalArithmetic(t.op, left.text, right.text)
	case filterExpr:
		return evalFilter(t, sc)
	case isNoneExpr:
		// An undefined name is none, so the lookup is done directly rather than by
		// evaluating first and catching the error.
		var absent bool
		if v, ok := t.operand.(varExpr); ok {
			_, present := sc.lookup(v.name)
			absent = !present
		}
		if absent {
			return boolValue(!t.negate), nil
		}
		v, err := evalExpr(t.operand, sc)
		if err != nil {
			return value{}, err
		}
		isNone := v.isNone
		if t.negate {
			return boolValue(!isNone), nil
		}
		return boolValue(isNone), nil
	case isMappingExpr:
		v, err := evalExpr(t.operand, sc)
		if err != nil {
			return value{}, err
		}
		return boolValue(v.isMap), nil
	case condExpr:
		// Jinja tests the condition's truthiness the same way an {% if %} does, so this reuses
		// evalCond rather than inventing a second rule.
		cond, err := evalCond(t.cond, sc)
		if err != nil {
			return value{}, err
		}
		if cond.truthy() {
			return evalExpr(t.then, sc)
		}
		return evalExpr(t.otherwise, sc)
	case isTrueExpr:
		v, err := evalExpr(t.operand, sc)
		if err != nil {
			return value{}, err
		}
		// A non-boolean is never "true" or "false": `1 is true` is False in Jinja2.
		if !v.isBool {
			return boolValue(false), nil
		}
		return boolValue(v.boolean == t.want), nil
	case isStringExpr:
		// A string is a value that is neither a sequence nor a dictionary nor a boolean. The
		// distinction the templates draw is exactly that coarse -- Gemma 3 asks whether content is
		// a string to decide between a plain turn and a list of parts -- so testing the flags is
		// the faithful answer rather than inferring from the text.
		v, err := evalExpr(t.operand, sc)
		if err != nil {
			return value{}, err
		}
		// A number is not a string, and neither is a null: `42 is string` and `none is string`
		// are both False in Jinja2. isNone was missing from the list, so a null answered True --
		// and a template guarding an optional value with `x is string` took the branch for a
		// value the caller had set to null. Measured against jinja2 3.1.6.
		return boolValue(!v.isList && !v.isMap && !v.isBool && !v.isNumber && !v.isNone), nil
	case isIterableExpr:
		v, err := evalExpr(t.operand, sc)
		if err != nil {
			return value{}, err
		}
		// Only a list. Jinja2 answers True for a string and for a dict as well, and the
		// difference is deliberate here: both real templates that use this test depend on a
		// string answering False. Llama 3.2 writes
		// `if message.content is mapping or message.content is iterable` to mean "content is a
		// list of parts, so JSON-encode it", and Gemma 3 reaches this branch only after
		// `is string` has already excluded strings. Under Jinja2's rule a plain string takes
		// the encode-it path and comes out quoted -- which is what
		// TestLlama32ToolMessageContentIsNotQuoted catches. See doc.go.
		return boolValue(v.isList), nil
	case definedExpr:
		_, ok := sc.lookup(t.name)
		return boolValue(ok), nil
	case indexDefinedExpr:
		base, err := evalExpr(t.index.base, sc)
		if err != nil {
			return value{}, err
		}
		key, err := evalExpr(t.index.index, sc)
		if err != nil {
			return value{}, err
		}
		if base.isMap {
			_, ok := base.fields[key.text]
			return boolValue(ok), nil
		}
		// A sequence subscript is defined only when the element exists; an out-of-range index
		// is the absent case, not an error, because that is what the template is asking about.
		if base.isList {
			n, err := strconv.Atoi(key.text)
			if err != nil {
				return boolValue(false), nil
			}
			return boolValue(n >= 0 && n < len(base.list)), nil
		}
		return boolValue(false), nil
	case attrDefinedExpr:
		base, err := evalExpr(t.base, sc)
		if err != nil {
			return value{}, err
		}
		if !base.isMap {
			return boolValue(false), nil
		}
		_, ok := base.fields[t.name]
		return boolValue(ok), nil
	case notExpr:
		v, err := evalExpr(t.inner, sc)
		if err != nil {
			return value{}, err
		}
		return boolValue(!v.truthy()), nil
	case binaryExpr:
		return evalBinary(t, sc)
	default:
		return value{}, fmt.Errorf("chat: internal error: unknown expression %T", e)
	}
}

// evalFilter applies one filter.
func evalFilter(f filterExpr, sc *scope) (value, error) {
	v, err := evalExpr(f.operand, sc)
	if err != nil {
		return value{}, err
	}
	switch f.name {
	case "trim":
		// Jinja2's do_trim is soft_str(value).strip(chars): it stringifies first, so a list
		// arrives as Python's repr. This package does not produce reprs (printErr explains
		// why), and reading v.text instead gives the empty string for every container -- so
		// `{{ messages | trim }}` rendered nothing at all rather than failing. Measured
		// against real Jinja2 on the same expression: this package produced "[]", Jinja2
		// produced "[[{'role': 'user', 'content': '  hi  '}]]". Refusing is the honest half:
		// a template doing this wants a container's text, which is not a thing this subset
		// has an answer for.
		if v.isList || v.isMap {
			return value{}, fmt.Errorf("chat: trim is a string filter; a template that "+
				"applies it to a %s is outside the supported subset", v.shapeName())
		}
		// print() rather than text: text holds the JSON spelling, so a boolean reached the
		// trimmer as "true" and came out as "true", where Jinja2's soft_str gives "True" --
		// measured, `{{ b|trim }}` was "true" here and "True" there.
		//
		// A null is special-cased ahead of it. print() spells one as "None" only when the
		// value is reached by a path that sets isNone with non-empty text; a JSON null's text
		// is empty, so removing this arm turned `{{ z|trim }}` from "None" into "". Measured
		// by removing it.
		if v.isNone {
			return strValue(strings.TrimSpace("None")), nil
		}
		return strValue(strings.TrimSpace(v.print())), nil
	case "tojson":
		// "tojson(indent=n)" asks for indented JSON; with no argument Python's json.dumps
		// default applies. The indent is a formatting choice the template made, so it has
		// to be honored -- the tool call is part of the prompt text.
		if f.kwargs != nil {
			if ie, ok := f.kwargs["indent"]; ok {
				iv, err := evalExpr(ie, sc)
				if err != nil {
					return value{}, err
				}
				n, convErr := strconv.Atoi(iv.print())
				if convErr != nil {
					return value{}, fmt.Errorf("chat: tojson indent %q is not a number", iv.print())
				}
				if n, err = checkIndent(n); err != nil {
					return value{}, err
				}
				return strValue(toJSONIndent(v, n)), nil
			}
		}
		if f.arg != nil {
			av, err := evalExpr(f.arg, sc)
			if err != nil {
				return value{}, err
			}
			// Jinja2's tojson takes the indent positionally too.
			n, convErr := strconv.Atoi(av.print())
			if convErr != nil {
				return value{}, fmt.Errorf("chat: tojson indent %q is not a number", av.print())
			}
			if n, err = checkIndent(n); err != nil {
				return value{}, err
			}
			return strValue(toJSONIndent(v, n)), nil
		}
		return strValue(toJSON(v)), nil
	case "first", "last":
		// Empty input yields none rather than an error: Qwen3's template writes
		// `content.split('</think>')|last` on a reply that may not contain the marker at all,
		// and a one-element split is the case that has to keep working. Jinja2 gives undefined
		// for both, which this package represents as none.
		if !v.isList {
			return value{}, fmt.Errorf("chat: %q needs a sequence", f.name)
		}
		if len(v.list) == 0 {
			return value{isNone: true}, nil
		}
		if f.name == "first" {
			return v.list[0], nil
		}
		return v.list[len(v.list)-1], nil
	case "list":
		// `selectattr` yields a generator in Jinja2, and every template that uses one writes
		// `|list` after it to get a sequence it can index and measure. This package's
		// selectattr returns a list already, so list is the identity on a sequence and splits a
		// string into its characters, which is what Jinja2 does for both.
		if v.isList {
			return v, nil
		}
		// A number is not iterable, so list() has nothing to yield: jinja2 raises "'int' object
		// is not iterable", and this answered 1 by counting the digits as characters.
		if v.isNumber || v.isBool || v.isNone {
			return value{}, fmt.Errorf("chat: list of %s is not defined; only a sequence, a "+
				"mapping or a string can be listed", orderShape(v))
		}
		// A mapping yields its keys, which is what `list(d)` is in Python and what jinja2 gives:
		// measured, `{{ m|list|length }}` is 1 for a one-key dict and this answered 0, because a
		// mapping's text is empty and the string branch counted its runes.
		if v.isMap {
			keys := slices.Sorted(maps.Keys(v.fields))
			items := make([]value, len(keys))
			for i, k := range keys {
				items[i] = strValue(k)
			}
			return listValue(items), nil
		}
		runes := []rune(v.text)
		// Charged by the number of elements it makes: this allocates one value per rune, so a
		// request-sized string becomes a request-sized slice of values, and a template may put
		// this filter inside a loop.
		if err := sc.budget.spend(len(runes)); err != nil {
			return value{}, err
		}
		items := make([]value, len(runes))
		for i, r := range runes {
			items[i] = strValue(string(r))
		}
		return listValue(items), nil
	case "string":
		// Jinja2's string filter renders the value the way `{{ }}` would, except that it turns
		// none into "None" where printing gives "". Mistral's template uses it to embed a tool
		// result's content in a JSON-ish frame, so the difference is visible in the prompt.
		if v.isNone {
			return strValue("None"), nil
		}
		return strValue(v.print()), nil
	case "selectattr":
		return evalSelectAttr(f, v, sc)
	case "length":
		if v.isList {
			return numberValue(strconv.Itoa(len(v.list))), nil
		}
		if v.isMap {
			// A mapping's length is its number of keys, which is Python's len for a dict.
			// Without this it fell through to the text branch and answered 0, because a
			// mapping's text form is empty -- measured against Jinja2 3.1.6, where a
			// three-field dict is 3 and this said 0. A template that measures a tool's
			// arguments before deciding how to print them took the wrong branch.
			return numberValue(strconv.Itoa(len(v.fields))), nil
		}
		// A number or a boolean has no length. Both used to reach the text branch below and
		// answer by counting characters -- `5|length` was 1 and `true|length` was 4 -- where
		// Jinja2 raises TypeError for either ("object of type 'int' has no len()"). The number
		// is the dangerous one: 1 is a plausible answer for a template measuring something, so
		// the wrong arm is taken with nothing to see.
		//
		// Refused rather than answered, which is what this package does everywhere a value has
		// no defined answer: isNumber exists for exactly this distinction, and `is string`
		// already consults it.
		if v.isNumber || v.isBool {
			return value{}, fmt.Errorf("chat: length of %s is not defined", v.print())
		}
		// Runes, not bytes: Jinja2's length is Python's len, which counts characters.
		// Measured against Jinja2 -- "中文" is 2 there and was 6 here, so a template
		// branching on a length threshold would have taken the other arm.
		return numberValue(strconv.Itoa(utf8.RuneCountInString(v.text))), nil
	default:
		return value{}, fmt.Errorf("chat: unsupported template filter %q", f.name)
	}
}

// evalSelectAttr keeps the items of a sequence whose named field passes a test.
//
// The three-argument form is the one published templates use --
// `messages|selectattr("role", "equalto", "user")|list` is how Mistral v0.3 and Nemo pick the
// turns they render -- and the one-argument form tests the field's truth instead, because Jinja2
// defaults the missing test to `boolean`. The two-argument form names a test from
// applyNamedTest's set, which is not the set `is` accepts: see that function for both lists and
// why they differ.
//
// A field the item does not have is a refusal rather than a skip: Jinja2 raises there, and a
// template asking about a field it did not set is a template whose branching this package cannot
// predict.
func evalSelectAttr(f filterExpr, seq value, sc *scope) (value, error) {
	if !seq.isList {
		return value{}, fmt.Errorf("chat: selectattr needs a sequence, got %s", seq.print())
	}
	// Keyword arguments are refused before the arity is counted. The other order reported
	// `selectattr(k=1)` as "takes 1 to 3 arguments, got 0" -- a count of zero for a call that
	// has an argument, and the wrong claim besides: the problem is the form, not how many.
	// The kwargs branch was unreachable for that input, which is why the message existed and
	// never appeared.
	if f.kwargs != nil {
		return value{}, fmt.Errorf("chat: selectattr does not take keyword arguments here")
	}
	if len(f.args) < 1 || len(f.args) > 3 {
		return value{}, fmt.Errorf("chat: selectattr takes 1 to 3 arguments, got %d", len(f.args))
	}
	args := make([]value, len(f.args))
	for i, a := range f.args {
		av, err := evalExpr(a, sc)
		if err != nil {
			return value{}, err
		}
		args[i] = av
	}
	field := args[0].print()
	testName := "boolean"
	if len(args) >= 2 {
		testName = args[1].print()
	}

	var kept []value
	// Charged by the sequence's length: selectattr applies a test per item, so its cost is
	// proportional to the sequence it was given rather than to the filter's own text.
	if err := sc.budget.spend(len(seq.list)); err != nil {
		return value{}, err
	}
	for _, item := range seq.list {
		fieldVal, ok := selectAttrField(item, field)
		if !ok {
			return value{}, fmt.Errorf("chat: selectattr %q: an item of the sequence has no field %q",
				field, field)
		}
		// args[2:] would panic on a one- or two-argument call: slicing past the end is fine
		// only when the start is within range, and args has to be at least 2 for that. The
		// test's own arguments are whatever came after the test name, empty when there is none.
		var testArgs []value
		if len(args) > 2 {
			testArgs = args[2:]
		}
		pass, err := applyNamedTest(testName, fieldVal, testArgs)
		if err != nil {
			return value{}, err
		}
		if pass {
			kept = append(kept, item)
		}
	}
	return listValue(kept), nil
}

// selectAttrField reads `field` from one sequence element.
//
// Dictionaries are the only elements with named fields in a chat template: a message is a map and
// a tool call is a map inside it. Attribute access on a plain string or number has no field to
// read, which is a refusal at the call site rather than a false here.
func selectAttrField(item value, field string) (value, bool) {
	if !item.isMap {
		return value{}, false
	}
	v, ok := item.fields[field]
	return v, ok
}

// applyNamedTest runs one Jinja2 test by name, with the arguments selectattr passes after it.
//
// The set is not the same one the `is` operator accepts, and the two overlap only on defined and
// none. `is` takes the seven type and presence tests a template inspects a value with (defined,
// none, mapping, iterable, string, true, false); selectattr filters a sequence by one field, where
// the interesting questions are "is this field present" and "does it equal that", so it takes
// defined, none, boolean and equalto/eq/sameas instead. Conflating the two sets is the mistake to
// avoid, and it is observable: `selectattr("role", "string")` reports "unsupported test" while
// `role is string` renders.
//
// Comparing is done here rather than by re-entering the parser because selectattr's arguments are
// values, not source text.
func applyNamedTest(name string, subject value, rest []value) (bool, error) {
	switch name {
	case "boolean":
		if len(rest) != 0 {
			return false, fmt.Errorf("chat: the boolean test takes no argument")
		}
		return subject.truthy(), nil
	case "equalto", "eq", "sameas":
		if len(rest) != 1 {
			return false, fmt.Errorf("chat: the %s test takes one argument", name)
		}
		return equalValues(subject, rest[0]), nil
	case "defined":
		if len(rest) != 0 {
			return false, fmt.Errorf("chat: the defined test takes no argument")
		}
		return !subject.isNone, nil
	case "none":
		if len(rest) != 0 {
			return false, fmt.Errorf("chat: the none test takes no argument")
		}
		return subject.isNone, nil
	}
	return false, fmt.Errorf("chat: unsupported test %q after selectattr", name)
}

// evalBinary evaluates a comparison or boolean operator.
func evalBinary(b binaryExpr, sc *scope) (value, error) {
	left, err := evalExpr(b.left, sc)
	if err != nil {
		return value{}, err
	}
	// Short-circuit, so `x is defined and x == y` does not evaluate y's read of x.
	switch b.op {
	case "and":
		if !left.truthy() {
			return boolValue(false), nil
		}
		right, err := evalExpr(b.right, sc)
		if err != nil {
			return value{}, err
		}
		return boolValue(right.truthy()), nil
	case "or":
		if left.truthy() {
			return boolValue(true), nil
		}
		right, err := evalExpr(b.right, sc)
		if err != nil {
			return value{}, err
		}
		return boolValue(right.truthy()), nil
	}

	right, err := evalExpr(b.right, sc)
	if err != nil {
		return value{}, err
	}
	switch b.op {
	case "==":
		return boolValue(equalValues(left, right)), nil
	case "!=":
		return boolValue(!equalValues(left, right)), nil
	case "<", ">", "<=", ">=":
		// Ordering compares two numbers or two strings, which is Python 3's rule, and refuses
		// every other pair. jinja2 raises TypeError for all of them: a string against a number,
		// and equally a string against a null, a boolean, a mapping or a sequence.
		//
		// The check compares shapes rather than the number flag alone. Checking only isNumber
		// refused `9 < "10"` and let `"text" < null` through to the text branch, where every
		// non-string's text is "" -- so `"text" < null` answered False and `< true` answered
		// True, both by comparing against an empty string. Measured, and the matrix found 44
		// of them at once.
		//
		// Answering a refused pair with False is worse than an error because False is
		// indistinguishable from a comparison that was answered.
		if !sameOrderShape(left, right) {
			return value{}, fmt.Errorf("chat: cannot order %s against %s; jinja2 refuses the "+
				"pair rather than comparing their text", orderShape(left), orderShape(right))
		}
		cmp, ok := compareValues(left, right)
		if !ok {
			return boolValue(false), nil
		}
		switch b.op {
		case "<":
			return boolValue(cmp < 0), nil
		case ">":
			return boolValue(cmp > 0), nil
		case "<=":
			return boolValue(cmp <= 0), nil
		default:
			return boolValue(cmp >= 0), nil
		}
	case "in":
		return evalIn(left, right, sc)
	default:
		return value{}, fmt.Errorf("chat: unsupported operator %q", b.op)
	}
}

// evalConcat folds the parts of a + chain, left to right.
//
// The fold decides on the running result rather than on the original operands, so 1 + 2 + 3 is 6
// and not "12" then "123", which is what Python's own left-to-right evaluation does.
func evalConcat(parts []expr, sc *scope) (value, error) {
	var acc *value
	for _, part := range parts {
		v, err := evalExpr(part, sc)
		if err != nil {
			return value{}, err
		}
		if acc == nil {
			acc = &v
			continue
		}
		sum, ok := addValues(*acc, v)
		if !ok {
			// Joining is the documented second reading of +, but it is joining *text*. A
			// container has no text -- print() gives "" for both a list and a mapping -- so
			// `{{ xs + xs }}` and `{{ m + m }}` rendered the empty string, and `{{ xs + n }}`
			// rendered "5", silently dropping the sequence. jinja2 raises for these (and
			// concatenates two lists, which this package does not do).
			//
			// Refused rather than special-cased: a template adding two containers is asking
			// for concatenation this subset does not implement, and empty output is the answer
			// that hides it.
			if acc.isList || acc.isMap || v.isList || v.isMap {
				return value{}, fmt.Errorf("chat: cannot join %s and %s; + concatenates text "+
					"and adds numbers, and neither side here has text",
					orderShape(*acc), orderShape(v))
			}
			sum = strValue(acc.print() + v.print())
		}
		acc = &sum
	}
	return *acc, nil
}

// evalIn answers the `in` operator over the three containers a template tests.
//
// The three take different answers and different costs, which is why this is one function rather
// than a branch inside evalBinary: a mapping is looked up by key, a sequence is scanned with
// equality, and a string is searched for a substring.
func evalIn(left, right value, sc *scope) (value, error) {
	// A mapping is tested by key, which is what "'tool_calls' in message" means in the
	// tool-call branches: does this message dict have that field at all. The lookup is on the
	// left operand's text because a JSON object's keys are always strings, so a numeric operand
	// can only ever mean its spelling -- the one reading that exists.
	if right.isMap {
		// A container on the left is an unhashable key. jinja2 raises "cannot use 'list' as a
		// dict key (unhashable type: 'list')", and this looked up its empty text, which is a key
		// no JSON object can have -- so it answered False. False reads as "the key is absent"
		// rather than "that cannot be a key".
		if left.isList || left.isMap {
			return value{}, fmt.Errorf("chat: cannot test membership of %s in a mapping; a "+
				"container cannot be a key", orderShape(left))
		}
		_, present := right.fields[left.text]
		return boolValue(present), nil
	}
	if !right.isList {
		// The right operand has to be a container. jinja2 raises "argument of type 'int' is not
		// a container or iterable" for `"x" in 5`, and this answered False because a number's
		// text is not a haystack for anything. False is the answer that hides: it reads as
		// "the substring is absent" rather than "there is nothing to search".
		if right.isNumber || right.isBool || right.isNone {
			return value{}, fmt.Errorf("chat: cannot test membership in %s; jinja2 requires a "+
				"container or iterable on the right of in", orderShape(right))
		}
		// Jinja2 also tests a substring in a string, which is what
		// "'user' in message['role']" means in the conditional templates write.
		//
		// The left operand has to be a string. jinja2 raises "'in <string>' requires string as
		// left operand, not int", and searching for a number's spelling answers a different
		// question: measured, `{{ 5 in "a5b" }}` was True here because "5" is in "a5b", which
		// reads as "the number 5 occurs in this text".
		if left.isNumber || left.isBool || left.isNone || left.isList || left.isMap {
			return value{}, fmt.Errorf("chat: cannot test whether %s occurs in a string; "+
				"jinja2 requires the left operand of an in-a-string test to be a string",
				orderShape(left))
		}
		// One step, not one per byte. A substring search is linear in the haystack, but the
		// haystack here is a single string value -- a field of one message -- so the work is
		// bounded by the request body and not multiplied by anything. Charging its length
		// refused a legitimate 190 KiB message, and the repetition this budget exists to catch
		// is the surrounding loop, which is charged separately.
		if err := sc.budget.spend(1); err != nil {
			return value{}, err
		}
		return boolValue(strings.Contains(right.print(), left.print())), nil
	}
	// One step per element compared, because a sequence's length *is* multiplied by the loops
	// around it -- the sequence comes from the request just as much as the string does.
	for _, item := range right.list {
		if err := sc.budget.spend(1); err != nil {
			return value{}, err
		}
		if equalValues(left, item) {
			return boolValue(true), nil
		}
	}
	return boolValue(false), nil
}

// addValues adds two integers, reporting false when either operand is not one.
//
// The text form is what is inspected, because that is where a number lives in this value type: a
// literal, a loop index and a variable from JSON all carry their digits there with isNumber unset
// in the first two cases. Parsing the text is therefore the check that makes `loop.index0 + 1`
// reach the right element, which is the whole reason + had to learn to add.
func addValues(a, b value) (value, bool) {
	if a.isBool || b.isBool || a.isList || b.isList || a.isMap || b.isMap || a.isNone || b.isNone {
		return value{}, false
	}
	x, err := strconv.ParseInt(a.text, 10, 64)
	if err != nil {
		return value{}, false
	}
	y, err := strconv.ParseInt(b.text, 10, 64)
	if err != nil {
		return value{}, false
	}
	// A sum outside int64 falls back to concatenation, which is the documented behaviour for
	// every other pair this function declines -- there is one fallback path, not two.
	//
	// The arithmetic used to be bounded at int32 and, on overflow, joined the operands: measured
	// before this, {{ 2147483647 + 1 }} rendered "21474836471". That is worse than either
	// alternative because it looks like a number and is not the one the template computed.
	// Jinja2 adds these exactly (Python's ints are unbounded), so int64 is the closest this
	// package can come without a big-integer dependency; a sum that exceeds it joins instead of
	// silently wrapping.
	if (y > 0 && x > math.MaxInt64-y) || (y < 0 && x < math.MinInt64-y) {
		return value{}, false
	}
	return value{text: strconv.FormatInt(x+y, 10), isNumber: true}, true
}

// equalValues compares two values by their string form, except for booleans and lists.
func equalValues(a, b value) bool {
	if a.isBool || b.isBool {
		// Two booleans compare by value.
		if a.isBool && b.isBool {
			return a.boolean == b.boolean
		}
		// A boolean compares equal to a number, because Python's bool is an int subclass:
		// `True == 1` is True there. Only the numeric partner, though -- `true == 'false'` was
		// the pair that made this arm strict in the first place, and a string is not a number.
		// Measured against jinja2 3.1.6: `True == 1`, `False == 0` and `True == 1.0` are all
		// True, while `true == 'true'` is False. Without this, `{{ b in [1, 2, 3] }}` answered
		// False for a list holding 1.
		num, other := a, b
		if b.isBool && !a.isBool {
			num, other = b, a
		}
		if other.isNumber {
			n, ok := orderOperand(num)
			if !ok {
				return false
			}
			m, ok := orderOperand(other)
			return ok && n == m
		}
		return false
	}
	// A container equals only the same kind of container, and a null only a null. Only isList was
	// checked, so a mapping and a null -- neither being a list -- fell through to the text
	// comparison and matched on two empty strings: `m == none` answered True for a non-empty
	// dict. jinja2 answers False. Nothing compared two mappings either, where text would have
	// said every dict equals every other.
	if a.isList != b.isList || a.isMap != b.isMap || a.isNone != b.isNone {
		return false
	}
	// A number equals only a number, by value. Comparing text instead made 5 == "5" true, where
	// Jinja2 answers False because the operands are an int and a str -- the same strictness the
	// boolean arm above was given, for the same reason, and this arm was left behind. Python's
	// 5 == 5.0 is True, so the two numeric spellings still compare by value rather than by text:
	// parse them, and fall back to text when either does not parse (NaN, and anything that is
	// not a number at all).
	if a.isNumber != b.isNumber {
		return false
	}
	if a.isNumber && b.isNumber {
		x, xerr := strconv.ParseFloat(a.text, 64)
		y, yerr := strconv.ParseFloat(b.text, 64)
		if xerr == nil && yerr == nil {
			return x == y
		}
	}
	return a.text == b.text
}

// maxJSONIndent bounds tojson's indent, because the value is multiplied by the nesting depth
// and the product becomes the length of a string.Repeat.
//
// Measured before this check: tojson(9223372036854775807) panicked with "makeslice: len out of
// range", and tojson(100000) on four short messages produced 2.4 MB of output. A template is
// model-file content, so neither is a shape a caller asked for.
//
// Python's json.dumps has no such bound, and a template in the wild writes a single digit. A
// limit well above anything a formatting choice needs keeps every real template working while
// turning the two failures above into an error the template author can read.
const maxJSONIndent = 1024

// checkIndent rejects an indent that would make the output unreasonably large. A negative
// indent is not an error: json.dumps treats 0 and negative alike as "no newlines", which the
// style already handles.
func checkIndent(n int) (int, error) {
	if n > maxJSONIndent {
		return 0, fmt.Errorf("chat: tojson indent %d is larger than the %d this renderer allows, "+
			"because the indent is repeated at every nesting level", n, maxJSONIndent)
	}
	return n, nil
}

// evalArithmetic applies one of the two arithmetic operators this package implements.
//
// It works on the operands' text because that is what a template produces: a number in a
// template is a string until something asks it to be arithmetic.
//
// Subtraction checks for overflow rather than wrapping. A template that indexes with
// loop.index - 1 never comes near a limit, but the operands are arbitrary text from the message
// list, so a value near MinInt64 can reach here -- measured, "-9223372036854775808" minus 1
// rendered "9223372036854775807", and MaxInt64 minus -1 wrapped the other way. Wrapping turns a
// number the template did not ask for into output, while an error names the operands.
func evalArithmetic(op, left, right string) (value, error) {
	a, aerr := strconv.Atoi(left)
	b, berr := strconv.Atoi(right)
	if aerr != nil || berr != nil {
		return value{}, fmt.Errorf("chat: arithmetic on non-numeric %q and %q", left, right)
	}
	switch op {
	case "-":
		if (b > 0 && a < math.MinInt64+b) || (b < 0 && a > math.MaxInt64+b) {
			return value{}, fmt.Errorf("chat: arithmetic overflow: %d - %d", a, b)
		}
		return numberValue(strconv.Itoa(a - b)), nil
	case "%":
		// Modulo by zero is an error rather than a panic or a zero, and the sign follows Go's
		// truncating division, which is not what Jinja (and Python's %) do for negative
		// operands. Templates only use this for parity tests on non-negative loop indices, so
		// the difference is unreachable from the ones this package renders; the error below is
		// what keeps it from becoming reachable by accident.
		if b == 0 {
			return value{}, fmt.Errorf("chat: modulo by zero")
		}
		if a < 0 || b < 0 {
			return value{}, fmt.Errorf("chat: modulo of a negative operand (%d %% %d) is not "+
				"supported; Jinja's result differs from Go's for those operands", a, b)
		}
		return numberValue(strconv.Itoa(a % b)), nil
	default:
		return value{}, fmt.Errorf("chat: unsupported arithmetic operator %q", op)
	}
}

// stringMethods is the set of methods this file implements on text. It gates the receiver-type
// check: a name outside it has to keep falling through to "not implemented", which is a
// different diagnostic -- join() parses anywhere and the caller needs to know the feature is
// missing, not that the receiver was a sequence.
var stringMethods = map[string]bool{
	"strip": true, "lstrip": true, "rstrip": true, "split": true,
	"startswith": true, "endswith": true,
}

// evalStringMethod evaluates `s.strip(...)` and its three siblings.
//
// The argument semantics are Python's, not Go's, and the difference matters for the templates
// this package targets: `s.strip("\n")` removes newlines from both ends (a character set), it
// does not remove the substring "\n". Qwen3's template writes `content.lstrip('\n')` and
// `m_content.split('</think>')`, so getting this wrong would leave the reasoning block in the
// prompt or cut it in the wrong place.
//
// split() with no argument splits on runs of whitespace, which is Python's rule and not Go's
// strings.Fields-by-name; it is implemented here rather than delegated because the empty
// separator has to be rejected as Python does, not silently treated as "no split".
func evalStringMethod(t callExpr, recv value, sc *scope) (value, error) {
	if !recv.isList && !recv.isMap && !recv.isNone && recv.isBool {
		return value{}, fmt.Errorf("chat: method %q called on a boolean", t.name)
	}
	// A number is not a string either, and the condition above asks about booleans only -- so
	// `{{ n.strip() }}` reached the string implementation with the text "5" and answered "5",
	// and `{{ n.startswith('a') }}` answered "False". Jinja2 refuses both ("'int object' has no
	// attribute 'strip'"). The quiet one is startswith: False is a plausible answer for a
	// template testing a prefix, so the wrong arm is taken with nothing to see.
	//
	// isNumber is what makes the distinction, the same flag length and `is string` consult.
	if stringMethods[t.name] && (recv.isList || recv.isMap || recv.isNone || recv.isNumber) {
		return value{}, fmt.Errorf("chat: method %q called on a %s, not a string", t.name,
			receiverShape(recv))
	}
	// items() is a mapping method, and the only one here that is not about text: it yields one
	// two-element sequence per field, which a `for key, val in ...` header unpacks. Mistral's
	// templates walk a tool's arguments that way. It is dispatched before the string methods so a
	// mapping is not asked for its text form first.
	if t.name == "items" {
		if !recv.isMap {
			return value{}, fmt.Errorf("chat: items() needs a mapping")
		}
		if len(t.args) != 0 {
			return value{}, fmt.Errorf("chat: items() takes no arguments")
		}
		// Sorted, so a prompt is reproducible. Python's dicts iterate in insertion order, which a
		// template cannot distinguish from any other fixed order as long as it is stable -- and
		// Go's map order is not. Tool arguments are JSON, whose field order is not meaningful.
		keys := slices.Sorted(maps.Keys(recv.fields))
		items := make([]value, len(keys))
		for i, k := range keys {
			items[i] = listValue([]value{strValue(k), recv.fields[k]})
		}
		return listValue(items), nil
	}
	s := recv.text
	switch t.name {
	case "strip", "lstrip", "rstrip":
		cut := " \t\r\n\v\f"
		if len(t.args) > 1 {
			return value{}, fmt.Errorf("chat: %s() takes at most one argument", t.name)
		}
		if len(t.args) == 1 {
			arg, err := evalExpr(t.args[0], sc)
			if err != nil {
				return value{}, err
			}
			if arg.text == "" {
				return value{}, fmt.Errorf("chat: %s of an empty set removes nothing", t.name)
			}
			cut = arg.text
		}
		switch t.name {
		case "strip":
			return strValue(strings.Trim(s, cut)), nil
		case "lstrip":
			return strValue(strings.TrimLeft(s, cut)), nil
		default:
			return strValue(strings.TrimRight(s, cut)), nil
		}
	case "split":
		var parts []string
		switch len(t.args) {
		case 0:
			parts = strings.Fields(s)
		case 1:
			sep, err := evalExpr(t.args[0], sc)
			if err != nil {
				return value{}, err
			}
			if sep.text == "" {
				return value{}, fmt.Errorf("chat: split of an empty separator is not supported")
			}
			parts = strings.Split(s, sep.text)
		default:
			return value{}, fmt.Errorf("chat: split() takes at most one argument")
		}
		// Charged by the parts it makes, like the list filter: `split` allocates one value per
		// part, so a template that calls it inside a loop pays for the whole string each time.
		if err := sc.budget.spend(len(parts)); err != nil {
			return value{}, err
		}
		out := make([]value, len(parts))
		for i, part := range parts {
			out[i] = strValue(part)
		}
		return value{list: out, isList: true}, nil
	case "startswith", "endswith":
		// Qwen3's released template guards its tool-response branch with these:
		// `not (message.content.startswith('<tool_response>') and
		// message.content.endswith('</tool_response>'))`. Without them the template does not
		// render at all, so this is what makes that checkpoint's own format usable rather
		// than a nicety.
		//
		// Python's signature also accepts a tuple of prefixes. There is no tuple type in this
		// package and no published template passes one, so a second argument is refused by
		// the arity check below rather than silently compared against the first.
		if len(t.args) != 1 {
			return value{}, fmt.Errorf("chat: %s() takes one argument", t.name)
		}
		arg, err := evalExpr(t.args[0], sc)
		if err != nil {
			return value{}, err
		}
		if t.name == "startswith" {
			return boolValue(strings.HasPrefix(s, arg.text)), nil
		}
		return boolValue(strings.HasSuffix(s, arg.text)), nil
	}
	// Everything else is refused at render time, because a method call parses anywhere: the
	// receiver is just an expression to the left of the dot, and the parser has no reason to
	// know which names are methods until something evaluates them.
	//
	// A "join" case lived here and could not be reached. Its argument is the separator and its
	// receiver has to be a sequence, but `s` above is recv.text, so the receiver a method call
	// can deliver is always text: `messages.join('-')` reads messages' text (empty) and then
	// fails "needs a sequence", and every other spelling does the same -- measured on five,
	// including one over a slice and one through a {% set %} binding. Jinja's join is a filter
	// (`list | join('-')`), and it is not in supportedFilters, so the parse refuses it before
	// this function runs. Removed rather than left as an unreachable branch: it made the
	// package look like it supported join.
	return value{}, fmt.Errorf("chat: method %q is not implemented", t.name)
}

// orderOperand renders a value for an ordering comparison.
//
// A boolean orders as Python's bool does, which is as the integer 1 or 0 -- `True < 5` is True
// there. Its text is "true", so comparing text put it after every digit and `<` came out the
// wrong way round. Measured against jinja2 3.1.6: `b < n` is True and `n < b` is False; this
// answered False and True until the spelling was corrected here.
func orderOperand(v value) (float64, bool) {
	if v.isBool {
		if v.boolean {
			return 1, true
		}
		return 0, true
	}
	n, err := strconv.ParseFloat(v.text, 64)
	if err != nil || math.IsNaN(n) {
		return 0, false
	}
	return n, true
}

// compareValues orders two scalars, reporting whether they are comparable at all.
//
// There is one numeric arm, not two. A second one used to follow it, testing only
// `left.isNumber && right.isNumber` and comparing the same way; every pair it could accept is
// already numeric under the arm above, which asks about numbers and booleans alike. Its caller
// makes that plain: evaluation refuses any pair `sameOrderShape` does not admit, and that admits
// only numeric-against-numeric or text-against-text, so the second arm could not be entered.
//
// Numbers compare numerically, everything else lexically. NaN and a failed parse give false
// rather than an error: a template comparing those is asking a question with no answer, and
// Jinja2 answers False for it.
func compareValues(left, right value) (int, bool) {
	if (left.isNumber || left.isBool) && (right.isNumber || right.isBool) {
		l, lok := orderOperand(left)
		r, rok := orderOperand(right)
		if !lok || !rok {
			return 0, false
		}
		switch {
		case l < r:
			return -1, true
		case l > r:
			return 1, true
		default:
			return 0, true
		}
	}
	return strings.Compare(left.text, right.text), true
}

// sliceBounds resolves a slice expression's two bounds against a length.
//
// Either bound may be absent. A negative bound counts from the end, and a bound outside the
// sequence is clamped rather than refused: the point of messages[1:] on a one-message
// conversation is "nothing after the first", and a template that guards the length should not
// also have to guard this. Python clamps too, which is what these templates were written against.
// sliceIndices evaluates a slice into the list of indices it selects, which is Python's
// slice.indices followed by the selection itself.
//
// Indices rather than a [start:end] range because a step can be negative, and then the two
// bounds mean the opposite of what a range needs: `[::-1]` selects every element backwards,
// while its absent bounds stand for len-1 and "before the first", not 0 and len. Python's own
// slice object resolves this by clamping in a step-dependent way, and reproducing that here is
// the only way `messages[::-1]` and `messages[3:0:-1]` both come out right.
//
// The alternative -- computing start and end and then walking -- is where this started, and it
// silently returned an empty result for a negative step because end < start is exactly the
// condition it used to clamp to empty.
func sliceIndices(t sliceExpr, sc *scope, n int) ([]int, error) {
	step := 1
	if t.step != nil {
		v, err := evalExpr(t.step, sc)
		if err != nil {
			return nil, err
		}
		step, err = strconv.Atoi(v.text)
		if err != nil {
			return nil, fmt.Errorf("chat: slice step %q is not a number", v.text)
		}
		// Python raises ValueError for a zero step rather than returning an empty result.
		// A template that wrote it meant something; reporting is what lets the caller fall back
		// instead of rendering a prompt with a silently empty loop.
		if step == 0 {
			return nil, fmt.Errorf("chat: slice step is zero")
		}
	}

	// Defaults depend on the direction, which is the whole reason this is not a [start:end]
	// calculation: with a negative step the walk starts at the last element and stops short of
	// the first, so the absent bounds are n-1 and -1 rather than 0 and n.
	start, end := 0, n
	if step < 0 {
		start, end = n-1, -1
	}

	if t.from != nil {
		v, err := evalExpr(t.from, sc)
		if err != nil {
			return nil, err
		}
		got, err := strconv.Atoi(v.text)
		if err != nil {
			return nil, fmt.Errorf("chat: slice start %q is not a number", v.text)
		}
		start = clampIndex(got, n, step)
	}
	if t.to != nil {
		v, err := evalExpr(t.to, sc)
		if err != nil {
			return nil, err
		}
		got, err := strconv.Atoi(v.text)
		if err != nil {
			return nil, fmt.Errorf("chat: slice end %q is not a number", v.text)
		}
		end = clampIndex(got, n, step)
	}

	var out []int
	if step > 0 {
		for i := start; i < end; i += step {
			out = append(out, i)
		}
	} else {
		for i := start; i > end; i += step {
			out = append(out, i)
		}
	}
	return out, nil
}

// clampIndex brings one bound into range for the direction of travel, which is what Python's
// slice.indices does before the walk.
//
// A negative bound counts from the end in both directions, so `[-1:]` is the last element and
// `[:-1]` is everything but it. The clamps then differ by direction: a forward walk may not
// start below 0 or go past n, while a backward walk may not start above n-1 or go below -1 --
// -1 being "past the beginning" for a negative step, not a wrap of the last element.
func clampIndex(i, n, step int) int {
	if i < 0 {
		i += n
	}
	if step > 0 {
		return max(0, min(i, n))
	}
	return max(-1, min(i, n-1))
}
