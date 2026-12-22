package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"

	"github.com/pplmx/orbix/internal/engine"
)

// Function calling, request side and response side.
//
// The two halves are inseparable, which is why they are one file. A server that renders tools
// into the prompt but never emits tool_calls answers a request with prose about a call it did not
// make; one that emits tool_calls without rendering tools answers as though the model knew the
// tools existed. The request-side fields used to be parsed only to be refused with a 400, and the
// message said so; what replaced that refusal is this file.
//
// The format is the model's, not this server's. Qwen2.5 asks for
//
//	<tool_call>
//	{"name": <name>, "arguments": <args>}
//	</tool_call>
//
// and Llama 3.1 for `{"name": …, "parameters": …}` inside a turn, and the two are different
// strings. The template renders the instructions, so the prompt half is exact; the response half
// parses the marker the model was told to use, which is why the set below is narrow and named.

// toolRequest is the request's tools member: the OpenAI shape, which every client sends.
//
// Only the three fields a chat template prints are kept. A caller may send more -- a strict
// schema flag, a vendor extension -- and dropping those is not the silent-ignore failure the rest
// of this package refuses: the template has no place to put them, and the tool signature the model
// reads is name, description and parameters.
type toolRequest struct {
	// Type is "function", which is the only kind OpenAI defines and the only one any template
	// here knows how to print. Anything else is refused by checkTools.
	Type string `json:"type"`
	// Function is nil when the member is malformed, which checkTools reports.
	Function *toolFunction `json:"function"`
}

type toolFunction struct {
	Name string `json:"name"`
	// Description is optional in the schema and empty is a real value.
	Description string `json:"description"`
	// Parameters is kept as raw JSON and re-emitted verbatim. Decoding it into a map and
	// encoding it again would sort its keys, and the signature the model reads would then differ
	// from the one the caller sent.
	Parameters json.RawMessage `json:"parameters"`
	// Strict is OpenAI's structured-outputs flag. It is refused rather than ignored when true,
	// because it promises the arguments match the schema exactly and that needs constrained
	// decoding: a caller relying on it would get arguments that parse but may not validate.
	Strict *bool `json:"strict"`
}

// toolChoice is the request's tool_choice, in the three shapes the schema defines.
//
// "auto", "none" and "required" are strings; a named function is an object. An omitted field
// means "auto" and a null means "no tools in play", which is what the four spellings in
// jsonAsks were about before the fields did anything.
type toolChoice struct {
	// Mode is "auto", "none", "required" or "named" after normalisation.
	Mode string
	// Name is the function a named choice selects.
	Name string
}

// modeAuto is what an absent tool_choice means.
const (
	modeAuto     = "auto"
	modeNone     = "none"
	modeRequired = "required"
	modeNamed    = "named"
)

// checkTools validates the tools member and returns the list a template can print.
//
// The refusals are about things a template or this server cannot honour, not about the shape of
// the caller's JSON -- those are decode errors and are named by the decoder.
func checkTools(raw json.RawMessage) ([]toolRequest, []engine.ToolSpec, error) {
	if !jsonAsks(raw) {
		return nil, nil, nil
	}
	// encoding/json decodes a JSON null array element into the zero value of toolRequest, so
	// `tools:[null]` reached the type check below as a tool with type "" and was refused for
	// the wrong reason. Name the null element itself instead of a member the caller never
	// sent.
	var rawTools []json.RawMessage
	if err := json.Unmarshal(raw, &rawTools); err != nil {
		return nil, nil, toolDecodeError("tools",
			`an array of {"type": "function", "function": {...}} objects`, err)
	}
	for i, rawTool := range rawTools {
		if bytes.Equal(bytes.TrimSpace(rawTool), []byte("null")) {
			field := fmt.Sprintf("tools[%d]", i)
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s must be a JSON object, but it is null", field),
				param:   field, code: "invalid_type",
			}
		}
	}
	var tools []toolRequest
	if err := json.Unmarshal(raw, &tools); err != nil {
		return nil, nil, toolDecodeError("tools",
			`an array of {"type": "function", "function": {...}} objects`, err)
	}
	if len(tools) == 0 {
		return nil, nil, nil
	}
	specs := make([]engine.ToolSpec, len(tools))
	seen := make(map[string]bool, len(tools))
	for i, t := range tools {
		field := fmt.Sprintf("tools[%d]", i)
		// A missing type decodes to "", which used to take the unsupported-type branch and
		// answer `type is ""`. It is the required member that is absent, so name that, the way
		// a conversation's tool_calls entries do.
		if t.Type == "" {
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s.type is required: function is the only tool type the "+
					"chat schema defines, and a tool with no type cannot be rendered as a "+
					"function tool", field),
				param: field + ".type", code: "missing_required_parameter",
			}
		}
		if t.Type != "function" {
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s.type is %q; function is the only tool type the "+
					"chat schema defines and the only one a chat template can print, so a %q "+
					"tool would reach no prompt", field, t.Type, t.Type),
				param: field + ".type", code: "unsupported_parameter",
			}
		}
		if t.Function == nil {
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s has no function member; a function tool is "+
					"{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": ...}}",
					field),
				param: field + ".function", code: "missing_required_parameter",
			}
		}
		name := t.Function.Name
		if strings.TrimSpace(name) == "" {
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s.function.name is required: the model calls a tool by "+
					"name, and an unnamed one could not be called", field),
				param: field + ".function.name", code: "missing_required_parameter",
			}
		}
		// Two tools with one name make every call to that name ambiguous, and the model has
		// no way to say which it meant.
		if seen[name] {
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s.function.name %q is declared more than once; a call "+
					"to it would name both tools, so the reply could not be acted on", field, name),
				param: field + ".function.name", code: "invalid_value",
			}
		}
		seen[name] = true
		if t.Function.Strict != nil && *t.Function.Strict {
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s.function.strict promises the arguments match the "+
					"schema exactly; the JSON constraint makes the arguments parse but "+
					"cannot match a named schema yet, so drop the flag or validate the "+
					"arguments in your own code",
					field),
				param: field + ".function.strict", code: "unsupported_parameter",
			}
		}
		params := strings.TrimSpace(string(t.Function.Parameters))
		if params == "" || params == "null" {
			// A tool with no arguments is a real shape, and a template prints parameters as
			// {} in that case rather than as nothing, which is what OpenAI's own examples show.
			params = "{}"
		} else if params[0] != '{' {
			// The schema calls function.parameters a JSON Schema object, and the template
			// prints it verbatim into the tool signature. A number, array, string or boolean
			// is not an object and would put a non-schema into the prompt the model reads;
			// refusing names the declaration rather than letting the template fail later.
			return nil, nil, &paramError{
				message: fmt.Sprintf("%s.function.parameters must be a JSON object, but it is %s",
					field, jsonValueTypeName(t.Function.Parameters)),
				param: field + ".function.parameters", code: "invalid_type",
			}
		}
		specs[i] = engine.ToolSpec{
			Name:        name,
			Description: t.Function.Description,
			Parameters:  params,
		}
	}
	return tools, specs, nil
}

// checkToolChoice normalises tool_choice against the tools the request declared.
func checkToolChoice(raw json.RawMessage, tools []toolRequest) (toolChoice, error) {
	// "none" has to be read before jsonAsks, which answers false for it: the helper exists so an
	// empty form is treated as "asked for nothing", and for tool_choice the string "none" is
	// exactly that -- but it is also a *decision* this server has to act on, by withholding the
	// tool list from the prompt. Normalising it to auto left the tools in the prompt, so
	// tool_choice "none" behaved like "auto" while the documentation said the tools were
	// withheld; measured before this fix, mode was "auto" for a request that sent "none".
	if strings.TrimSpace(string(raw)) == `"none"` {
		return toolChoice{Mode: modeNone}, nil
	}
	if !jsonAsks(raw) {
		return toolChoice{Mode: modeAuto}, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		switch s {
		case modeAuto, modeNone, modeRequired:
			return toolChoice{Mode: s}, nil
		default:
			return toolChoice{}, &paramError{
				message: fmt.Sprintf("tool_choice %q is not one of auto, none, required, or "+
					"{\"type\": \"function\", \"function\": {\"name\": ...}}", s),
				param: "tool_choice", code: "invalid_value",
			}
		}
	}
	var named struct {
		Type     string        `json:"type"`
		Function *toolFunction `json:"function"`
	}
	if err := json.Unmarshal(raw, &named); err != nil {
		return toolChoice{}, toolDecodeError("tool_choice",
			`"auto", "none", "required", or an object naming one function`, err)
	}
	// Each way a named choice can be incomplete is reported against the member that is wrong,
	// with the code the same failure gets on a call inside messages[i].tool_calls: a missing
	// type or function is missing_required_parameter, a wrong type is unsupported_parameter,
	// and a blank name names the inner member. The old single sentence on tool_choice told a
	// client nothing about which of the three to edit, and nothing could branch on it.
	if named.Type == "" {
		return toolChoice{}, &paramError{
			message: "tool_choice.type is required: function is the only tool type the chat " +
				"schema defines, and a choice with no type cannot name a tool",
			param: "tool_choice.type", code: "missing_required_parameter",
		}
	}
	if named.Type != "function" {
		return toolChoice{}, &paramError{
			message: fmt.Sprintf("tool_choice.type is %q; function is the only tool type the "+
				"chat schema defines", named.Type),
			param: "tool_choice.type", code: "unsupported_parameter",
		}
	}
	if named.Function == nil {
		return toolChoice{}, &paramError{
			message: "tool_choice.function is required: a named choice names the function to " +
				"force, so a choice with no function object cannot be honoured",
			param: "tool_choice.function", code: "missing_required_parameter",
		}
	}
	if strings.TrimSpace(named.Function.Name) == "" {
		return toolChoice{}, &paramError{
			message: "tool_choice.function.name is required: a named choice names one tool of " +
				"this request, and an unnamed one names nothing",
			param: "tool_choice.function.name", code: "missing_required_parameter",
		}
	}
	name := named.Function.Name
	for _, t := range tools {
		if t.Function != nil && t.Function.Name == name {
			return toolChoice{Mode: modeNamed, Name: name}, nil
		}
	}
	// A name that is not in the list is refused rather than passed to the prompt: no template
	// here prints "call only this function", so honouring it would mean answering with whatever
	// the model chose while the caller believes the constraint held.
	return toolChoice{}, &paramError{
		message: fmt.Sprintf("tool_choice names %q, which is not one of the tools this request "+
			"declares; a template can only force a tool by printing its constraint, and this "+
			"server does not rewrite the prompt that way, so the choice would not be honoured",
			name),
		param: "tool_choice.function.name", code: "invalid_value",
	}
}

// checkToolMessages validates the tool turns in a conversation and converts them for rendering.
//
// A tool result is a real turn a model reads, so unlike the fields above it is no longer refused:
// Qwen2.5's template renders it as a <tool_response> inside a user turn, and Llama 3.1's puts it
// in an ipython turn. What is still refused is a tool turn that cannot be placed: one with no
// content, or a tool_call_id naming a call the conversation never made -- the model would read a
// result for a call it cannot see.
func checkToolMessages(msgs []chatMessage) ([]engine.Turn, error) {
	// Calls are added as the conversation is walked, so a result can only name a call
	// declared on an earlier assistant turn -- what the refusal message promises. Pre-
	// collecting every id let a result placed before its call pass, and the model would
	// then read an answer to a question that had not been asked yet.
	calls := make(map[string]bool)
	turns := make([]engine.Turn, len(msgs))
	for i, m := range msgs {
		for _, c := range m.parsedToolCalls {
			calls[c.ID] = true
		}
		turn := engine.Turn{Role: m.Role, Text: string(m.Content)}
		for _, c := range m.parsedToolCalls {
			turn.ToolCalls = append(turn.ToolCalls, engine.ToolCall{
				ID: c.ID, Name: c.Name, Arguments: c.Arguments,
			})
		}
		switch {
		case m.Role == "tool":
			if strings.TrimSpace(turn.Text) == "" {
				return nil, &paramError{
					message: fmt.Sprintf("messages[%d] is a tool result with no content; the "+
						"model reads the result as the answer to its call, so an empty one "+
						"is a turn it cannot act on", i),
					param: fmt.Sprintf("messages[%d].content", i), code: "missing_required_parameter",
				}
			}
			if m.ToolCallID != "" && !calls[m.ToolCallID] {
				return nil, &paramError{
					message: fmt.Sprintf("messages[%d].tool_call_id is %q, which no earlier "+
						"assistant turn declared; the model would read a result for a call it "+
						"cannot see", i, m.ToolCallID),
					param: fmt.Sprintf("messages[%d].tool_call_id", i), code: "invalid_value",
				}
			}
		case m.ToolCallID != "":
			return nil, &paramError{
				message: fmt.Sprintf("messages[%d] carries tool_call_id but its role is %q, "+
					"not \"tool\"; a call id only means anything on the turn that answers it",
					i, m.Role),
				param: fmt.Sprintf("messages[%d].tool_call_id", i), code: "invalid_value",
			}
		}
		turns[i] = turn
	}
	return turns, nil
}

// proseSpan is one piece of a reply the parser returned as prose, as a byte range into the text it
// was given.
//
// The ranges exist because a caller that reports per-token log probabilities has to describe the
// same text the response shows, and the parser is what decides which parts of the reply those are.
// Recomputing them by searching for the markers again would be a second implementation of the same
// rule, and the two would drift the first time either changes.
//
// Concatenating them yields exactly the prose string parseToolCalls returns -- trimming included.
// That is the property the logprob list depends on, and it is why the ranges are computed by the
// same code that computes the string rather than alongside it: a span that disagrees with the text
// reports the probability of bytes the caller cannot see.
type proseSpan struct {
	// start and end are byte offsets into the text parseToolCallsSpans was given.
	start, end int
}

// parseToolCalls extracts the calls in a generated assistant turn.
//
// The marker set is the two the published templates ask for, and the text outside them is the
// assistant's prose. The rules are deliberately narrow because the alternative -- a lenient parser
// that guesses -- turns a model's ordinary text into a call:
//
//   - a call is exactly <tool_call> … </tool_call>, with the JSON object between them;
//   - an unclosed <tool_call> ends the reply and is not a call, because the model was cut off
//     mid-object and emitting half a call would hand the caller arguments that do not parse;
//   - the JSON must be an object with a non-empty "name". A "name" of the wrong type, or one
//     whose "arguments" is neither an object nor a string, is not a call: the response schema
//     says arguments is a JSON object, and passing a caller something else would fail in their
//     code far from this response.
//
// The returned text is what remains once the calls are removed, trimmed of the whitespace the
// template's own layout leaves around them. A model that wrote no calls returns its text
// unchanged, so this cannot alter an ordinary reply.
func parseToolCalls(text string) (string, []toolCall) {
	prose, calls, _ := parseToolCallsSpans(text)
	return prose, calls
}

// parseToolCallsSpans is parseToolCalls plus the byte ranges the prose came from.
//
// The spans are the untrimmed pieces, in reply order, and concatenating them gives the text with
// the calls cut out -- before the empty-prose and no-call special cases below, which is what a
// caller mapping tokens to what the response shows needs. Those special cases are about the prose
// *string*: an empty one is what an all-call reply trims to, and a reply with no calls keeps its
// text exactly, but the mapping is the same in both.
func parseToolCallsSpans(text string) (string, []toolCall, []proseSpan) {
	const open, closeTag = "<tool_call>", "</tool_call>"
	if !strings.Contains(text, open) {
		return text, nil, []proseSpan{{0, len(text)}}
	}
	var calls []toolCall
	var spans []proseSpan
	var prose strings.Builder
	rest := text
	// base is where rest starts in text, so the spans can be expressed in text's offsets.
	base := 0
	for {
		start := strings.Index(rest, open)
		if start < 0 {
			prose.WriteString(rest)
			// `>= 0` here would append a zero-length span when the reply ends on a marker, and
			// trimSpans' `start < end` drops it again -- the two guards cover the same shape, so
			// mutating either one alone leaves the spans unchanged. Both are kept because either
			// caller may one day stop running the other's filter; the test asserts the end result
			// (no empty span reaches a caller) rather than which guard removed it.
			if len(rest) > 0 {
				spans = append(spans, proseSpan{base, len(text)})
			}
			break
		}
		prose.WriteString(rest[:start])
		// Same pairing as above, one line earlier: a marker at offset 0 has no leading prose, and
		// the zero-length span `>= 0` would emit is dropped by trimSpans' `start < end`.
		if start > 0 {
			spans = append(spans, proseSpan{base, base + start})
		}
		body := rest[start+len(open):]
		end := strings.Index(body, closeTag)
		// end == 0 is reachable -- an opening marker followed at once by its close -- and must
		// take the complete-pair path, not this one. Flipping to `<= 0` still produces the right
		// answer for it, because a complete pair with an empty body fails decodeToolCall and is
		// released as text below, which is what this branch does with a cut-off fragment too.
		// Two paths that agree on this input; TestParseToolCallsTreatsAnEmptyMarkerPairAsText
		// pins the answer so an edit to either path has to keep them agreeing.
		if end < 0 {
			// Cut off mid-call: the fragment cannot be a call, and keeping it as prose would put
			// a bare "<tool_call>" in front of a caller who asked for text. It is dropped
			// instead, along with whatever followed it -- so a truncated reply loses its tail.
			// When this is the only marker the whole text comes back unchanged from the
			// len(calls) == 0 return below, which is the common shape: a model that started a
			// call and stopped has produced no calls, and its prose is all there is to show.
			break
		}
		c, ok := decodeToolCall(body[:end])
		if !ok {
			// Text that merely looks like a call stays text. The alternative is dropping what
			// the model wrote because it mentioned the marker.
			whole := rest[start : start+len(open)+end+len(closeTag)]
			prose.WriteString(whole)
			spans = append(spans, proseSpan{base + start, base + start + len(whole)})
			base += start + len(whole)
			rest = body[end+len(closeTag):]
			continue
		}
		calls = append(calls, c)
		base += start + len(open) + end + len(closeTag)
		rest = body[end+len(closeTag):]
	}
	if len(calls) == 0 {
		return text, nil, []proseSpan{{0, len(text)}}
	}
	trimmed, ranges := trimSpans(prose.String(), spans)
	return trimmed, calls, ranges
}

// trimSpans trims the given spans the way strings.TrimSpace trims their concatenation, and returns
// the result together with the trimmed ranges.
//
// The spans are recorded as the reply is walked, before the parse knows whether the whitespace
// around the calls is part of the answer. It is not: the templates wrap a call in newlines of their
// own, so the parser drops them, and the logprob list has to drop the tokens that produced them
// too. Keeping the two in one place is what stops the ranges from drifting from the string.
func trimSpans(prose string, spans []proseSpan) (string, []proseSpan) {
	trimmed := strings.TrimSpace(prose)
	if trimmed == "" {
		return "", nil
	}
	// The counts are byte counts, and strings.TrimSpace trims a rune at a time; counting the
	// difference in lengths gives the byte count of the whitespace actually removed, which is
	// what the span walk below needs.
	left := len(prose) - len(strings.TrimLeftFunc(prose, unicode.IsSpace))
	right := len(prose) - len(strings.TrimRightFunc(prose, unicode.IsSpace))

	// Walk the spans in order, dropping the first `left` bytes and then the last `right` of what
	// remains.
	out := make([]proseSpan, 0, len(spans))
	for _, sp := range spans {
		start, end := sp.start, sp.end
		if left > 0 {
			drop := min(left, end-start)
			start += drop
			left -= drop
		}
		if start < end {
			out = append(out, proseSpan{start, end})
		}
	}
	for i := len(out) - 1; i >= 0 && right > 0; i-- {
		drop := min(right, out[i].end-out[i].start)
		out[i].end -= drop
		right -= drop
		if out[i].end == out[i].start {
			out = out[:i]
		}
	}
	return trimmed, out
}

// toolCall is one call parsed out of a reply.
type toolCall struct {
	// ID is empty until the response assigns one; see assignToolCallIDs.
	ID string
	// Name is the function the model asked for.
	Name string
	// Arguments is the JSON object text, kept verbatim so the caller sees the model's own
	// spelling.
	Arguments string
}

// decodeToolCall decodes the JSON between the markers.
func decodeToolCall(body string) (toolCall, bool) {
	var v struct {
		Name      json.RawMessage `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		// Parameters is Llama 3.1's spelling of the same field, and its template asks for it
		// by name. Accepting both is not leniency about malformed input: the two families
		// really do instruct the model differently, so which key arrives is a property of the
		// checkpoint being served.
		Parameters json.RawMessage `json:"parameters"`
	}
	if err := json.Unmarshal([]byte(body), &v); err != nil {
		return toolCall{}, false
	}
	var name string
	if err := json.Unmarshal(v.Name, &name); err != nil || strings.TrimSpace(name) == "" {
		return toolCall{}, false
	}
	args := v.Arguments
	if len(args) == 0 {
		args = v.Parameters
	}
	switch {
	case len(args) == 0:
		// No arguments member at all. The schema calls arguments a string containing an
		// object, so {} is the honest answer for a tool that takes none.
		args = json.RawMessage(`{}`)
	case jsonKind(args) == '{':
		// Already an object, which is what Qwen2.5 emits. Verbatim.
	case jsonKind(args) == '"':
		// A JSON string holding the object, which is what OpenAI's response schema specifies
		// and what a model trained on that phrasing emits. Unquote it so the response carries
		// a string in both cases.
		var s string
		if err := json.Unmarshal(args, &s); err != nil {
			return toolCall{}, false
		}
		if !isJSONObjectText(s) {
			return toolCall{}, false
		}
		args = json.RawMessage(s)
	default:
		return toolCall{}, false
	}
	return toolCall{Name: name, Arguments: string(args)}, true
}

// isJSONObjectText reports whether text is exactly one JSON object: it parses as JSON and
// its first non-space byte is '{'. A first-byte check alone accepted `{not json`,
// `{} trailing` and `{}{}`, none of which a JSON parser in the caller's code can read as
// one object; both the response parser and argumentsText use this same test.
func isJSONObjectText(text string) bool {
	trimmed := json.RawMessage(strings.TrimSpace(text))
	if jsonKind(trimmed) != '{' {
		return false
	}
	var obj map[string]json.RawMessage
	return json.Unmarshal(trimmed, &obj) == nil
}

// jsonKind returns the first non-space byte of a raw JSON value, or 0.
func jsonKind(raw json.RawMessage) byte {
	for _, b := range raw {
		switch b {
		case ' ', '\t', '\n', '\r':
			continue
		}
		return b
	}
	return 0
}

// jsonValueTypeName says what JSON value a raw value is, in the spec's words, using the same
// first-byte classification jsonKind applies. It is for messages that must name what arrived
// without quoting an arbitrarily large value back.
func jsonValueTypeName(raw json.RawMessage) string {
	switch jsonKind(raw) {
	case '{':
		return "object"
	case '[':
		return "array"
	case '"':
		return "string"
	case 't', 'f':
		return "boolean"
	case 'n':
		return "null"
	case 0:
		return "empty"
	default:
		return "number"
	}
}

// assignToolCallIDs gives each call the identifier the response reports.
//
// The model does not write ids, and the schema requires one, so the server makes them: call_ and
// a per-response counter, which is the shape OpenAI's own responses carry and what a client echoes
// back in tool_call_id. The id is stable within a response and unique across responses because it
// is built from the response id.
func assignToolCallIDs(responseID string, calls []toolCall) []toolCall {
	out := make([]toolCall, len(calls))
	for i, c := range calls {
		c.ID = fmt.Sprintf("call_%s_%d", responseID, i)
		out[i] = c
	}
	return out
}

// toolCallsJSON renders calls in the shape the response schema documents: a list of objects with
// id, type and a function carrying name and arguments.
//
// arguments is a string, not an object. OpenAI's schema says "a JSON string", every SDK unmarshals
// it as one, and a response carrying an object fails in the client rather than here.
func toolCallsJSON(calls []toolCall) []map[string]any {
	out := make([]map[string]any, len(calls))
	for i, c := range calls {
		out[i] = map[string]any{
			"id":   c.ID,
			"type": "function",
			"function": map[string]string{
				"name":      c.Name,
				"arguments": c.Arguments,
			},
		}
	}
	return out
}

// resolveToolCallMessages decodes the tool_calls on each message and fills parsedToolCalls.
//
// It is separate from checkToolMessages because the two answer different questions and a caller
// needs the first to fix the second: this one is "is this JSON the shape the schema documents",
// and that one is "is the conversation these calls describe one the model can read".
//
// A call's arguments are required to be a JSON object, either spelled as an object or as a string
// containing one -- the two spellings the response itself can carry, and the two real clients use.
// Anything else is refused here rather than passed to a template that would print it as text the
// model cannot use.
func resolveToolCallMessages(msgs []chatMessage) error {
	// A call id names one call for the whole conversation: a tool result refers to its
	// call by id alone, so an id that is missing or shared by two calls leaves the answer
	// ambiguous. Checked across every assistant turn.
	seenIDs := make(map[string]bool)
	for i := range msgs {
		raw := msgs[i].ToolCalls
		if !jsonAsks(raw) || isEmptyJSONArray(raw) {
			continue
		}
		if msgs[i].Role != "assistant" {
			return &paramError{
				message: fmt.Sprintf("messages[%d].tool_calls is set but its role is %q; only an "+
					"assistant turn makes calls, and a template renders them inside one",
					i, msgs[i].Role),
				param: fmt.Sprintf("messages[%d].tool_calls", i), code: "invalid_value",
			}
		}
		var wire []struct {
			ID   string `json:"id"`
			Type string `json:"type"`
			// A pointer, as on toolRequest: Function is nil when the member is absent or
			// null, and was decoded as a zero struct before, so a call missing its function
			// was reported as one whose function.name was missing -- a member the caller
			// never sent.
			Function *struct {
				Name string `json:"name"`
				// Kept raw so the object form and the string form can both be checked; see
				// argumentsText.
				Arguments json.RawMessage `json:"arguments"`
			} `json:"function"`
		}
		// A null element decodes into the zero value of the anonymous struct, which used to
		// be reported as a call whose function.name was missing. The caller sent an element
		// that is not an object at all, so name it as invalid_type instead.
		var rawCalls []json.RawMessage
		if err := json.Unmarshal(raw, &rawCalls); err == nil {
			for j, rawCall := range rawCalls {
				if bytes.Equal(bytes.TrimSpace(rawCall), []byte("null")) {
					field := fmt.Sprintf("messages[%d].tool_calls[%d]", i, j)
					return &paramError{
						message: fmt.Sprintf("%s must be a JSON object, but it is null", field),
						param:   field, code: "invalid_type",
					}
				}
			}
		}
		if err := json.Unmarshal(raw, &wire); err != nil {
			return toolDecodeError(fmt.Sprintf("messages[%d].tool_calls", i),
				`an array of {"id", "type", "function": {"name", "arguments"}} objects`, err)
		}
		calls := make([]engine.ToolCall, len(wire))
		for j, c := range wire {
			field := fmt.Sprintf("messages[%d].tool_calls[%d]", i, j)
			if strings.TrimSpace(c.ID) == "" {
				return &paramError{
					message: fmt.Sprintf("%s.id is required: a tool result names the call it "+
						"answers by id, so a call with no id could not be answered", field),
					param: field + ".id", code: "missing_required_parameter",
				}
			}
			if seenIDs[c.ID] {
				return &paramError{
					message: fmt.Sprintf("%s.id %q is declared more than once; a tool result "+
						"names one call by id, so the answer would be ambiguous", field, c.ID),
					param: field + ".id", code: "invalid_value",
				}
			}
			seenIDs[c.ID] = true
			// The decoded type was never checked, and the renderer prints every call as
			// type "function": an unknown or missing type would be silently rewritten in
			// the prompt the model reads. Refuse it as the tools[].type check does, naming
			// this call's own field.
			if c.Type == "" {
				return &paramError{
					message: fmt.Sprintf("%s.type is required: function is the only tool type "+
						"the chat schema defines, and a call with no type cannot be rendered "+
						"as a function call", field),
					param: field + ".type", code: "missing_required_parameter",
				}
			}
			if c.Type != "function" {
				return &paramError{
					message: fmt.Sprintf("%s.type is %q; function is the only tool type the "+
						"chat schema defines, and the renderer prints every call as type "+
						"\"function\", so accepting this one would rewrite what the caller sent",
						field, c.Type),
					param: field + ".type", code: "unsupported_parameter",
				}
			}
			if c.Function == nil {
				return &paramError{
					message: fmt.Sprintf("%s.function is required: a call names the function "+
						"it invokes, so a call with no function object cannot be rendered",
						field),
					param: field + ".function", code: "missing_required_parameter",
				}
			}
			if strings.TrimSpace(c.Function.Name) == "" {
				return &paramError{
					message: fmt.Sprintf("%s.function.name is required: a call with no name "+
						"names no tool, so the turn it belongs to cannot be rendered", field),
					param: field + ".function.name", code: "missing_required_parameter",
				}
			}
			args, err := argumentsText(c.Function.Arguments)
			if err != nil {
				code := "invalid_value"
				var shape *argumentsShapeError
				if errors.As(err, &shape) {
					code = "invalid_type"
				}
				return &paramError{
					message: fmt.Sprintf("%s.function.arguments %v", field, err),
					param:   field + ".function.arguments", code: code,
				}
			}
			calls[j] = engine.ToolCall{ID: c.ID, Name: c.Function.Name, Arguments: args}
		}
		msgs[i].parsedToolCalls = calls
	}
	return nil
}

// toolDecodeFailure turns the decoder's Go-worded type failure into the JSON path and JSON
// type words the caller wrote.
//
// The decoder's own message names the Go declarations behind these nested shapes --
// "[]server.toolRequest", or an anonymous struct with its field tags -- which the caller
// never wrote and cannot act on. The failing member and its JSON type say what to edit.
// want is used when the value itself is not the expected aggregate; a deeper member names
// its own JSON type through goTypeName.
func toolDecodeFailure(prefix, want string, err error) string {
	var te *json.UnmarshalTypeError
	if !errors.As(err, &te) {
		return fmt.Sprintf("%s must be %s: %s", prefix, want, err)
	}
	if te.Field == "" || te.Field == prefix {
		return fmt.Sprintf("%s must be %s, but it is %s", prefix, want, jsonTypeName(te.Value))
	}
	return fmt.Sprintf("%s must be %s, but it is %s",
		toolFieldPath(prefix, te.Field), goTypeName(te.Type), jsonTypeName(te.Value))
}

// toolDecodeError turns a JSON type failure in one of the tool shapes into the same
// invalid_type answer every other wrong-typed field gets: the param is the JSON path of the
// member that arrived with the wrong type, and the message names that member and the type it
// is expected to have. The failure used to be invalid_value on the container field, so a client
// branching on invalid_type treated tools[0].function.name sent as a number as a well-typed
// request with a bad value.
//
// Anything that is not an UnmarshalTypeError keeps the decoder's message and the container
// field, with invalid_value: there is no failing member to point at.
func toolDecodeError(prefix, want string, err error) *paramError {
	var te *json.UnmarshalTypeError
	if !errors.As(err, &te) {
		return &paramError{
			message: toolDecodeFailure(prefix, want, err),
			param:   prefix, code: "invalid_value",
		}
	}
	param := prefix
	if te.Field != "" && te.Field != prefix {
		param = toolFieldPath(prefix, te.Field)
	}
	return &paramError{message: toolDecodeFailure(prefix, want, err), param: param, code: "invalid_type"}
}

// toolFieldPath joins the decoder's dotted field path to prefix, spelling digit segments as
// array indexes so the result is the path the caller finds in their own body.
func toolFieldPath(prefix, field string) string {
	var b strings.Builder
	b.WriteString(prefix)
	for _, seg := range strings.Split(field, ".") {
		if seg == "" {
			continue
		}
		if strings.IndexFunc(seg, func(r rune) bool { return r < '0' || r > '9' }) < 0 {
			b.WriteByte('[')
			b.WriteString(seg)
			b.WriteByte(']')
		} else {
			b.WriteByte('.')
			b.WriteString(seg)
		}
	}
	return b.String()
}

// argumentsShapeError is an arguments value whose JSON type is neither an object nor a string.
//
// The caller turns this into invalid_type with the JSON type that arrived: a number, array,
// boolean or null is the wrong type, not a string whose value is malformed. The two cases need
// different codes because a client branches on `code` to know whether to rewrite the shape or
// fix the text inside it.
type argumentsShapeError struct {
	kind string
}

func (e *argumentsShapeError) Error() string {
	return fmt.Sprintf("must be a JSON object or a string containing one, but it is %s", e.kind)
}

// argumentsText normalises a call's arguments to the JSON object text a template prints.
//
// Both spellings the response can carry are accepted: an object (what Qwen2.5 emits and what an
// SDK that sends its own history back produces) and a string containing an object (what OpenAI's
// schema specifies and what the response below writes). Absent means no arguments, which is a real
// shape and becomes {}.
func argumentsText(raw json.RawMessage) (string, error) {
	switch {
	case len(raw) == 0:
		return "{}", nil
	case jsonKind(raw) == '{':
		return string(raw), nil
	case jsonKind(raw) == '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return "", fmt.Errorf("is not a JSON string: %w", err)
		}
		if !isJSONObjectText(s) {
			return "", fmt.Errorf("is a string that does not contain a JSON object: %q", s)
		}
		return s, nil
	default:
		return "", &argumentsShapeError{kind: jsonValueTypeName(raw)}
	}
}

// toolCallGate holds back the part of a streamed reply that may still become a tool call.
//
// Streaming a tool-calling reply is not the same problem as streaming text. A call is only a call
// once its closing marker arrives, so the bytes between <tool_call> and </tool_call> cannot be
// shown as they are generated -- a client that received them as content would render a JSON blob
// in the middle of an answer, and the tool_calls array that replaces them arrives only at the end.
// The alternatives are to buffer the whole reply and emit nothing until it finishes (which makes
// streaming pointless) or to hold back exactly the suspect part, which is what this does:
//
//   - text before any '<' goes out immediately, since a call cannot start without one;
//   - a '<' that could still become "<tool_call>" is held, at most that marker's length minus one
//     byte, so a plain '<' in prose costs one chunk of latency and nothing else;
//   - once the opening marker matches, everything up to and including </tool_call> is held.
//
// A held region that turns out not to be a call is released on flush, so text that merely mentions
// the marker still reaches the client.
//
// text is the only source of truth: sent decides how far the client's copy goes and never what the
// reply contains. parseToolCalls runs over the whole of text at the end regardless of how much was
// released, which is why withholding a call's bytes loses nothing -- the call is reported from
// text. push carries no decision from one push to the next beyond "a call is open": a single push
// may hold the end of one call, prose, and the whole of the next, and each region is handled in the
// order it appears, so what a client reads does not depend on where the token boundaries fell.
type toolCallGate struct {
	// text is everything pushed so far.
	text string
	// sent is how much of text the client's copy covers: everything before it was either
	// released as prose or withheld for good as part of a call.
	sent int
	// inCall is true once an opening marker has matched and its closing marker has not.
	inCall bool
	// dropped counts the bytes withheld for good as part of a call. It exists for the stream
	// reader: a described token may only carry a log probability when its text reaches the
	// client, and this is how the reader tells "held for now" from "gone". sent cannot say it,
	// because it advances over both -- what the client's copy covers is the same whether the
	// bytes went out or were dropped. Measured before it existed: with tools declared,
	// `x <tool_call>{...}</tool_call> y` reported logprob entries for the call's own bytes.
	dropped int
}

const (
	toolCallOpen  = "<tool_call>"
	toolCallClose = "</tool_call>"
)

// push adds generated text and returns what may now be sent.
//
// One push may hold several regions -- the tail of a call, the prose between two calls, the whole
// of the next call -- so the work is a loop over them rather than one decision. Every exit leaves
// sent at the first byte whose release is still undecided, which is what makes the output depend on
// the text and not on where the caller split it: the same reply pushed whole and pushed a byte at a
// time must release the same bytes in the same order.
func (g *toolCallGate) push(gen string) string {
	g.text += gen
	var out strings.Builder
	for {
		if g.inCall {
			// Inside a call nothing is released; the close marker ends it, and the call itself
			// is reported through the response's tool_calls rather than as content.
			// j is never 0: g.sent only advances past a whole marker pair, so the close marker
			// cannot sit at the first byte still undecided. The comparison is `< 0` because that
			// is what Index reports for "not found" -- `<= 0` would treat a hypothetical 0 as
			// unterminated, and no input reaches it.
			j := strings.Index(g.text[g.sent:], toolCallClose)
			if j < 0 {
				// Unterminated so far. flush and parseToolCalls decide once, from the whole
				// text, whether this was a call; nothing inside the marker goes out as prose
				// either way.
				break
			}
			g.inCall = false
			body := g.text[g.sent+len(toolCallOpen) : g.sent+j]
			end := g.sent + j + len(toolCallClose)
			if _, ok := decodeToolCall(body); !ok {
				// A marker pair that does not hold a call is text, by the same rule the parser
				// uses: text that merely mentions the marker stays text, because dropping what
				// the model wrote is worse than showing a marker. Measured before this check:
				// `<tool_call></</tool_call>Hi` streamed "Hi" where the blocking body returned
				// the whole string, since the parser found no call and returned its input.
				//
				// The bytes between the markers are released here as prose, which is what the
				// already-released text before them leads into.
				out.WriteString(g.text[g.sent:end])
				g.sent = end
				continue
			}
			// The call's own bytes are dropped, which is the point: what the client sees is
			// the parsed call. sent moves just past the marker, not to the end of the text --
			// anything after it in this same push is prose, or the next call, and dropping it
			// would lose output the client never gets another chance to see.
			skip := j + len(toolCallClose)
			g.sent += skip
			g.dropped += skip
			continue
		}
		i := strings.Index(g.text[g.sent:], toolCallOpen)
		if i < 0 {
			// No complete marker yet. Release everything except a tail that is a prefix of the
			// opening marker -- that is the only way a marker can still be forming across a
			// chunk boundary.
			safe := g.safeEnd()
			// `>= g.sent` is the same function: when safe equals sent there is nothing between
			// them to write, so the branch appends the empty string and leaves sent where it was.
			if safe > g.sent {
				out.WriteString(g.text[g.sent:safe])
				g.sent = safe
			}
			break
		}
		// Everything before the marker is prose and goes out; the marker itself opens a region
		// whose release is decided by the pass above, which may find its close in this same push.
		out.WriteString(g.text[g.sent : g.sent+i])
		g.sent += i
		g.inCall = true
	}
	return out.String()
}

// safeEnd is the offset just past the last byte of text that can be released as prose: a tail that
// is a prefix of the opening marker is held, because the next push may complete it.
func (g *toolCallGate) safeEnd() int {
	for n := min(len(toolCallOpen)-1, len(g.text)-g.sent); n > 0; n-- {
		if strings.HasPrefix(toolCallOpen, g.text[len(g.text)-n:]) {
			return len(g.text) - n
		}
	}
	return len(g.text)
}

// flush returns whatever is still held once generation has ended.
//
// A complete call is never released here: parseToolCalls is what turns it into tool_calls, and
// duplicating its bytes as content would show the caller both the JSON and the parsed call. An
// unterminated opening marker is a different matter, and which way it goes depends on the rest of
// the reply: parseToolCalls drops a cut-off fragment when the reply holds a complete call beside
// it, and returns the whole text unchanged when it holds none -- so a reply that began a call and
// stopped has produced no calls, and its prose is all there is to show. Releasing the held region
// exactly when the parser will call it prose is what keeps the streamed and non-streamed answers
// the same text; dropping it unconditionally lost "Let me check. <tool_call>{...}" off the end of
// a streamed reply whose blocking answer kept it.
func (g *toolCallGate) flush() string {
	if g.inCall {
		if _, calls := parseToolCalls(g.text); len(calls) > 0 {
			// The parser will drop this fragment too, so releasing it would put a call's bytes
			// in front of the caller as prose.
			return ""
		}
	}
	out := g.text[g.sent:]
	g.sent = len(g.text)
	return out
}
