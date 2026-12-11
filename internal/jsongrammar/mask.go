package jsongrammar

import "math"

// Index is a vocabulary's byte trie, built once and shared by every Mask over that vocabulary.
//
// It is the expensive half of a mask: it reads every token's bytes, orders the ids by byte prefix
// and owns the trie arrays. A mask is one parser position plus a few scratch buffers, so a server
// that answers many JSON requests for one tokenizer builds the index once and calls
// NewMaskWithIndex per request.
//
// An Index is immutable after NewIndex and therefore safe for concurrent use; masks built from one
// index are independent and may run in parallel, but a Mask itself is not safe for concurrent use
// -- it carries the parser position and reusable buffers, the same rule it had before the split.
//
// The vocabulary's byte slices are not copied, the same ownership rule NewMask states: a caller
// that mutates a token's bytes after NewIndex corrupts every mask built on the index.
type Index struct {
	// vocab is the vocabulary the trie was built from. It is kept so NewMaskWithIndex needs no
	// second argument: a mask cannot be built against a vocabulary the index was not built
	// from, which would silently answer with ids that tokenize differently.
	vocab [][]byte
	tree  maskIndex
}

// NewIndex builds the trie for a vocabulary whose token id → bytes mapping is bytes.
func NewIndex(bytes [][]byte) *Index {
	return &Index{vocab: bytes, tree: buildMaskIndex(bytes)}
}

// NewMaskWithIndex returns a mask for the vocabulary index was built from.
//
// The index is shared read-only; each call returns an independent mask, so concurrent requests
// do not see each other's parser position.
func NewMaskWithIndex(index *Index) *Mask {
	return &Mask{bytes: index.vocab, tree: &index.tree}
}

// Mask decides which vocabulary entries may be emitted next.
//
// It is the piece that turns the grammar into something a sampler can use: at every step the
// engine hands it a row of logits and the tokenizer's byte view of the vocabulary, and it sets
// every forbidden logit to negative infinity. What is left is the distribution the model would
// have had if it had only been allowed to say things that keep the reply valid.
//
// # Why the vocabulary's bytes and not its text
//
// A token is not text. A byte-level vocabulary spells one character as up to four tokens, and a
// token's own bytes may be an incomplete character -- which is precisely the state the grammar
// has to be able to sit in. MaskedTokens therefore works over []byte from the tokenizer, and a
// token that contributes no bytes at all (a control token, a piece the vocabulary marks as
// markup) is refused, because emitting it changes nothing the grammar can see and the reply
// would spin in place.
type Mask struct {
	state State
	// bytes holds each token's byte contribution, indexed by token id. It is built once from
	// the vocabulary and reused for every step of every request.
	bytes [][]byte
	// tree is the vocabulary as a byte trie: it turns the per-step question from "replay every
	// token" into "walk the prefixes the grammar still accepts". It is shared by every mask
	// built from the same Index, so it is read-only.
	tree *maskIndex
	// allowedIDs is the scratch list of the ids the current step admits, in trie order.
	allowedIDs []int32
	// saved holds the admitted logits across a row rewrite, so the sparse rewrite can restore
	// them after filling the row.
	saved []float32
	// bits is the scratch bitmap the dense rewrite uses, one bit per token id.
	bits []uint64
	// arena is the scratch stack the replay works on: a copy of the parser's own stack, plus
	// room for the containers a token opens.
	arena []container
	// replay is the stack buffer Allowed replays a single token on.
	replay []container
	// infChunk is a run of negative infinity copied over a row rather than storing it one
	// entry at a time; a copy of 1024 floats is one vectorized move.
	infChunk []float32
}

// NewMask returns a mask for a vocabulary whose token id → bytes mapping is bytes.
//
// It builds a private Index. A caller that makes many masks over one vocabulary -- a server
// answering many constrained requests -- should build the index once with NewIndex and call
// NewMaskWithIndex per mask; this function exists for the one-mask callers and the tests.
//
// The slice is not copied: a caller that mutates it after this call corrupts the mask. That is
// the same ownership rule Model.Logits states, and for the same reason -- copying the slice
// headers per request would cost more than the feature is worth.
func NewMask(bytes [][]byte) *Mask {
	return NewMaskWithIndex(NewIndex(bytes))
}

// Reset returns the mask to the start of a document.
func (m *Mask) Reset() {
	m.state = State{}
}

// State exposes the parser, which a test uses to report where a step was refused.
//
// It has no production caller: the two questions a reply path asks are answered by Complete and
// Close, which this method's return value would only duplicate. It is kept for Allowed's test,
// where a failing case has to say which position the mask was in -- a message naming the byte and
// the budget is not enough to tell a wrong verdict from a wrong setup.
func (m *Mask) State() *State { return &m.state }

// Allowed reports whether token id may be emitted next, without changing the mask.
//
// after is how many further tokens the reply may use *after* this one -- the budget left once
// this token is spent. That definition, rather than "tokens including this one", is what makes
// the bound a property of the state the token leaves behind: the question "can this document
// still be closed in after tokens, each of which emits at least one byte?" is answered by
// comparing after against the bytes the shortest ending needs. With the other convention the same
// comparison is off by one in one caller and correct in the next, which is how this function
// spent several revisions disagreeing with itself.
//
// It answers by replaying the token's bytes over a private copy of the state, which is the only
// correct way to ask: a token may open a brace, close two, or straddle a number's end, and each of
// those is a change to the parser's position rather than a property of the token alone.
func (m *Mask) Allowed(id int32, after int) bool {
	if id < 0 || int(id) >= len(m.bytes) || after < 0 {
		return false
	}
	bs := m.bytes[id]
	if len(bs) == 0 {
		// A token that emits nothing would let a reply spin without the grammar advancing.
		return false
	}
	st, ok := m.replayToken(bs)
	if !ok {
		return false
	}
	n := st.minFinishTokens()
	return n >= 0 && n <= after
}

// replayToken applies bs to a private copy of the mask's position.
//
// The stack has to be copied rather than shared: a token that closes a container and then opens
// another appends at an index the mask's own stack still holds, which would corrupt the position.
// One copy per call is enough because only this token's bytes run on it.
func (m *Mask) replayToken(bs []byte) (State, bool) {
	depth := len(m.state.stack)
	need := depth + len(bs) + 1
	if cap(m.replay) < need {
		m.replay = make([]container, need)
	}
	stack := m.replay[:depth:need]
	copy(stack, m.state.stack)
	st := m.state
	st.stack = stack
	for _, b := range bs {
		if !st.Step(b) {
			return State{}, false
		}
	}
	return st, true
}

// Accept consumes a token that was actually emitted.
//
// A token the mask would have refused is still consumed here rather than reported: the sampler
// is expected to obey the mask, and a caller that bypasses it -- by stopping early, by a
// temperature that produced an id the mask never saw -- has a reply to describe either way.
// Refusing would leave the mask out of step with the text, which is worse than a slightly wrong
// position. The return value says whether the token was legal, for a caller that wants to log it.
func (m *Mask) Accept(id int32) bool {
	if id < 0 || int(id) >= len(m.bytes) {
		return false
	}
	ok := true
	for _, b := range m.bytes[id] {
		if !m.state.Step(b) {
			// The state refuses the rest, and Step has already restored it. Stop rather than
			// keep trying bytes that would each be refused: the position is now "somewhere
			// valid", which is the best available answer.
			ok = false
			break
		}
	}
	return ok
}

// Close returns the bytes that finish the document, or nil when it cannot be finished.
//
// It has no production caller, and it is kept for the tests that use it as an observation point:
// replaying a whole reply through Accept and then asking Close is how "the bytes this mask let
// through always parse" is asserted without going through a model. The reply path does not use it
// -- internal/server's closeJSON re-derives the suffix from the reply text with State.Finish,
// because only the text is in hand on both the streamed and the blocking path.
//
// The mask's own budget rule keeps the ending short enough, so nil here means the reply was cut by
// something other than the token budget -- a stop string, cancellation -- and a caller has to
// decide whether to emit what it has.
func (m *Mask) Close() []byte { return m.state.Finish() }

// Complete reports whether a whole document has been emitted.
func (m *Mask) Complete() bool { return m.state.Complete() }

// Apply sets every forbidden logit to negative infinity and reports how many remain.
//
// The row is modified in place, which is what the engine's other masks do -- a copy per step
// would allocate once per token for a 32k vocabulary. The count is returned so a caller can tell
// a saturated distribution from a stuck one: zero means no token can continue the document, which
// happens only when the budget rule refuses every candidate, and the caller should close the
// document rather than sample.
//
// It answers the whole vocabulary in one walk of the trie index: a token whose byte prefix the
// grammar refuses cannot be allowed, so its whole subtree is skipped. The tokens that survive are
// measured against the budget once per trie node rather than once per token, and the row is then
// rewritten in one of two ways chosen by how many ids were admitted -- see rewrite.
func (m *Mask) Apply(logits []float32, remaining int) int {
	n := min(len(logits), len(m.bytes))
	m.allowedIDs = m.allowedIDs[:0]
	after := remaining - 1
	if after >= 0 && n > 0 && len(m.tree.order) > 0 {
		m.walk(after)
	}
	// A row longer than the vocabulary belongs to no token the mask can reason about, so those
	// entries are masked rather than left as candidates the sampler could pick.
	if n < len(logits) {
		defer m.fillInf(logits[n:])
	}
	if n == 0 {
		return 0
	}
	// The walk may admit ids past a short logits row; those are not part of this step.
	if n < len(m.bytes) {
		kept := m.allowedIDs[:0]
		for _, id := range m.allowedIDs {
			if int(id) < n {
				kept = append(kept, id)
			}
		}
		m.allowedIDs = kept
	}
	m.rewrite(logits[:n])
	return len(m.allowedIDs)
}

// walk fills m.allowedIDs with the tokens the grammar admits, using the trie index.
//
// The trie makes the vocabulary's structure do the work the old loop did per token: every node
// stands for one byte prefix, so a prefix the grammar refuses prunes every token under it with a
// single step. A token whose bytes end at a node is measured once for the whole block of ids that
// spell it, because they all leave the parser in the same position.
func (m *Mask) walk(after int) {
	m.ensureArena()
	depth := len(m.state.stack)
	// One private copy of the parser's stack: the replay below appends into the arena, and the
	// mask's own position must not see those appends. The copy also gives every node room to
	// append, so a token that opens containers does not allocate.
	room := depth + m.tree.maxLen + 1
	stack := m.arena[:depth:room]
	copy(stack, m.state.stack)
	start := m.state
	start.stack = stack
	m.visit(0, start, room, after)
}

// visit walks the subtree of node, whose prefix leaves the parser in st.
//
// st is a value copy of the parent's position: its fields belong to this node, and its stack
// points into the replay arena. Step is always called on such a copy, never on a position another
// visit still uses. A byte may close a container and the next one may open another, which would
// append above the parent's stack length -- so a child that ends up shorter than its parent gets
// its own copy from the arena before descending. Visits are depth-first, so only memory a live
// visit can still read needs protecting, and a sibling starts from the parent's position again.
func (m *Mask) visit(node int32, st State, free, after int) {
	nd := &m.tree.nodes[node]
	if nd.term > nd.lo {
		// Every id in the terminal block spells this node's prefix, so they all leave the
		// parser in st: one budget answer covers the block.
		if n := st.minFinishTokens(); n >= 0 && n <= after {
			m.allowedIDs = append(m.allowedIDs, m.tree.order[nd.lo:nd.term]...)
		}
	}
	if nd.nchild == 0 {
		return
	}
	protect := len(st.stack)
	for i := int32(0); i < nd.nchild; i++ {
		child := int32(nd.first) + i
		next := st
		if !next.Step(m.tree.nodes[child].label) {
			continue
		}
		// The step that reached this node closed a container, so from here a token that opens
		// one could append into the stack still being read above; the subtree gets its own copy.
		// The source is read, never written, so the copy itself is always safe.
		childFree := free
		if len(next.stack) < protect {
			next.stack, childFree = m.privateStack(next.stack, childFree)
		}
		m.visit(child, next, childFree, after)
	}
}

// privateStack copies src into the replay arena and returns it with room for one token's opens.
func (m *Mask) privateStack(src []container, free int) ([]container, int) {
	need := len(src) + m.tree.maxLen + 1
	if free+need > len(m.arena) {
		// The old arena stays alive through the slices of the visits that already copied out
		// of it, and their contents are never needed here: only the new copy's source is read.
		m.arena = make([]container, max(free+need, 2*len(m.arena)))
	}
	stack := m.arena[free : free+len(src) : free+need]
	copy(stack, src)
	return stack, free + need
}

// ensureArena sizes the replay arena for the parser's current depth and one token's opens.
//
// A copy is taken at most once per depth along a visit path, so the first segment plus one
// segment per byte of the longest token covers every visit. It is an upper bound: a run only
// reaches the later segments when a token closes containers and opens new ones.
func (m *Mask) ensureArena() {
	depth := len(m.state.stack)
	room := depth + m.tree.maxLen + 1
	// A private copy keeps its own length -- as low as zero, as high as depth+maxLen -- and
	// needs room for the rest of a token's opens.
	segment := depth + 2*m.tree.maxLen + 1
	need := room + (m.tree.maxLen+1)*segment
	if len(m.arena) < need {
		m.arena = make([]container, need)
	}
}

// rewrite sets every logit whose id is not in m.allowedIDs to negative infinity.
//
// Two strategies, because the admitted set is all of the row in one state (inside a string almost
// every piece is a legal prefix) and a fifth of it in another:
//
//   - Sparse: save the admitted values, copy negative infinity over the whole row, restore them.
//     The fill is one vectorized copy per 16 KiB, and the two passes over the admitted ids are
//     the only scattered accesses.
//   - Dense: set the admitted bits, then walk the row once and rewrite the rest. The bitmap is
//     cleared with memclr, which is cheaper than the scattered restore once the admitted set is
//     wide enough.
//
// The threshold is where the measurements crossed on a 152k row: the sparse path costs two
// scattered passes over the admitted ids, the dense one a pass over the whole row.
func (m *Mask) rewrite(row []float32) {
	n := len(row)
	allowed := len(m.allowedIDs)
	if allowed == 0 {
		m.fillInf(row)
		return
	}
	if allowed*3 > n {
		m.rewriteDense(row)
		return
	}
	if cap(m.saved) < allowed {
		m.saved = make([]float32, allowed)
	}
	saved := m.saved[:allowed]
	for i, id := range m.allowedIDs {
		saved[i] = row[id]
	}
	m.fillInf(row)
	for i, id := range m.allowedIDs {
		row[id] = saved[i]
	}
}

// rewriteDense masks a row whose admitted set is too wide for the sparse rewrite.
func (m *Mask) rewriteDense(row []float32) {
	n := len(row)
	words := (n + 63) / 64
	if cap(m.bits) < words {
		m.bits = make([]uint64, words)
	}
	bits := m.bits[:words]
	clear(bits)
	for _, id := range m.allowedIDs {
		bits[id>>6] |= 1 << (id & 63)
	}
	for id := range n {
		if bits[id>>6]&(1<<(id&63)) == 0 {
			row[id] = negInf
		}
	}
}

// fillInf copies negative infinity over row.
func (m *Mask) fillInf(row []float32) {
	if len(m.infChunk) == 0 {
		chunk := make([]float32, 1024)
		for i := range chunk {
			chunk[i] = negInf
		}
		m.infChunk = chunk
	}
	chunk := m.infChunk
	for len(row) > len(chunk) {
		copy(row, chunk)
		row = row[len(chunk):]
	}
	copy(row, chunk[:len(row)])
}

// negInf is the value a forbidden logit takes.
//
// It is float32's negative infinity rather than a large negative number. The sampler's log-softmax
// subtracts the row's maximum and exponentiates the rest, so -inf becomes exactly probability zero,
// while a finite sentinel like -1e9 becomes a number that rounds to zero only when the rest of the
// row is large. The difference is observable: a finite sentinel survives a temperature division
// into a tiny positive probability, which is how an early version of this admitted a forbidden
// token at high temperature.
var negInf = float32(math.Inf(-1))

// maskIndex is the vocabulary as a byte trie flattened into arrays.
//
// Node 0 is the empty prefix and each node owns a contiguous range of order: the tokens whose
// bytes are exactly the node's prefix come first, and one contiguous child range per distinct
// next byte follows. The construction sorts the ids into that layout; visit walks it.
type maskIndex struct {
	// order holds token ids grouped by prefix. Tokens that emit no bytes are left out: they can
	// never be allowed, and leaving them out keeps the trie's terminal blocks honest.
	order []int32
	// nodes is the trie; a node's children are consecutive entries, so a child needs no edge.
	nodes []trieNode
	// maxLen is the longest non-empty token, which bounds how many containers one token can
	// open and therefore the room the replay stack needs per node.
	maxLen int
}

// trieNode is one byte prefix.
type trieNode struct {
	lo     int32 // first position of the node's range in order
	term   int32 // end of the terminal block, where the child ranges begin
	first  int32 // first child node, or -1
	nchild int32
	label  byte // the byte this node's edge carries; unset for the root
}

// trieRec is one vocabulary entry while the trie is being built: the id the mask reports, the
// length the trie needs, and the token's first bytes packed big-endian so a level's partition
// reads them without chasing the tokenizer's byte slices.
//
// Keeping the record in the sorted array rather than the id is what makes the build sequential:
// an id would have to be resolved through the vocabulary on every pass, and the first partition
// scatters the ids away from their slice headers.
type trieRec struct {
	key    uint64
	id     int32
	length int32
}

// recByte returns the record's byte at depth.
func recByte(r trieRec, depth int, tokens [][]byte) byte {
	if depth < 8 {
		return byte(r.key >> (56 - 8*uint(depth)))
	}
	return tokens[r.id][depth]
}

// buildMaskIndex lays the vocabulary out as a trie, breadth first by depth.
//
// The order is a stable partition per level rather than a comparison sort: at each depth every
// node's range is split into its terminal block and its byte groups with a counting pass, so the
// cost is proportional to the bytes in the vocabulary and the number of nodes, not to
// len(order)*log(len(order)). A node with a single token needs no pass at all, which is what keeps
// the deep levels -- where most prefixes are spelled by one token -- cheap.
func buildMaskIndex(tokens [][]byte) maskIndex {
	var idx maskIndex
	n := 0
	for _, bs := range tokens {
		idx.maxLen = max(idx.maxLen, len(bs))
		if len(bs) > 0 {
			n++
		}
	}
	if n == 0 {
		return idx
	}
	recs := make([]trieRec, 0, n)
	for id, bs := range tokens {
		if len(bs) == 0 {
			continue
		}
		var key uint64
		for i := 0; i < len(bs) && i < 8; i++ {
			key |= uint64(bs[i]) << (56 - 8*uint(i))
		}
		recs = append(recs, trieRec{key: key, id: int32(id), length: int32(len(bs))})
	}
	idx.order = make([]int32, n)
	// A token contributes one node per byte it has, and sharing prefixes only removes nodes, so
	// len(recs) is the common-case bound; a vocabulary of long, mostly distinct tokens grows the
	// slice past it, which append handles.
	nodes := make([]trieNode, 1, n)
	ends := make([]int32, 1, n)
	nodes[0] = trieNode{lo: 0, term: 0, first: -1}
	ends[0] = int32(n)
	scratch := make([]trieRec, n)

	var counts [256]int32
	var starts, cursor [256]int32
	var seen []byte
	layer := []int32{0}
	var next []int32
	for depth := 0; len(layer) > 0; depth++ {
		next = next[:0]
		for _, node := range layer {
			lo, hi := nodes[node].lo, ends[node]
			if hi-lo == 1 {
				r := recs[lo]
				if int(r.length) == depth {
					nodes[node].term = hi
					continue
				}
				child := int32(len(nodes))
				nodes = append(nodes, trieNode{lo: lo, term: lo, first: -1, label: recByte(r, depth, tokens)})
				ends = append(ends, hi)
				nodes[node].first, nodes[node].nchild = child, 1
				next = append(next, child)
				continue
			}
			// Split the range: tokens whose bytes end here first, then one group per next
			// byte, in byte order.
			term := 0
			seen = seen[:0]
			for i := lo; i < hi; i++ {
				r := recs[i]
				if int(r.length) == depth {
					term++
					continue
				}
				b := recByte(r, depth, tokens)
				if counts[b] == 0 {
					seen = append(seen, b)
				}
				counts[b]++
			}
			// The groups are emitted in byte order, which is what makes a parent's child
			// nodes consecutive and the layout reproducible. seen is at most 256 entries.
			for i := 1; i < len(seen); i++ {
				for j := i; j > 0 && seen[j-1] > seen[j]; j-- {
					seen[j-1], seen[j] = seen[j], seen[j-1]
				}
			}
			at := lo + int32(term)
			for _, b := range seen {
				starts[b] = at
				cursor[b] = at
				at += counts[b]
			}
			at = lo
			for i := lo; i < hi; i++ {
				r := recs[i]
				if int(r.length) == depth {
					scratch[at] = r
					at++
					continue
				}
				b := recByte(r, depth, tokens)
				scratch[cursor[b]] = r
				cursor[b]++
			}
			copy(recs[lo:hi], scratch[lo:hi])
			nodes[node].term = lo + int32(term)
			first := int32(len(nodes))
			for _, b := range seen {
				child := int32(len(nodes))
				nodes = append(nodes, trieNode{lo: starts[b], term: starts[b], first: -1, label: b})
				ends = append(ends, starts[b]+counts[b])
				next = append(next, child)
				counts[b] = 0
			}
			if len(seen) > 0 {
				nodes[node].first, nodes[node].nchild = first, int32(len(seen))
			}
		}
		layer, next = next, layer
	}
	for i, r := range recs {
		idx.order[i] = r.id
	}
	idx.nodes = nodes[:len(nodes):len(nodes)]
	return idx
}
