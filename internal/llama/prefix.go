package llama

import (
	"fmt"
	"slices"
)

// PrefixIndex remembers token prefixes whose keys and values are already in the
// pool, so a later request that starts with the same tokens can attach them
// instead of recomputing them.
//
// This is the reason to page a KV cache at all beyond memory accounting. A block
// holds one fixed run of positions, and for a given model those positions' keys and
// values depend only on the token prefix, never on which request produced them: two
// conversations with the same system prompt genuinely share the same KV state, not
// merely similar state. Sharing the block therefore costs one reference count and
// saves the whole prefill of the shared part -- the part that is usually the longest
// and most expensive, since it is re-sent verbatim on every turn.
//
// The index is keyed on the hash of a block's token run together with the chain that precedes
// it, so a key identifies a position rather than a piece of text. That distinction is
// correctness, not tidiness: a block's keys and values depend on the absolute positions its
// tokens sat at, because the rotation is a function of the position. Keying on the run alone
// meant a prompt that repeated a block -- one sentence over and over -- had its later
// occurrences overwrite the earlier ones, and a later request attached one position's keys and
// values at another. Measured on Gemma 3 270M, that was 29 nats of logit error and a changed
// most-likely token, with fluent text the whole time.
//
// A hash collision would attach the wrong keys and values too, which produces the same kind of
// fluent garbage, so entries also store the token run and compare it. A collision then costs a
// rejected hit, not a wrong result.
//
// The index holds a reference on every block it remembers. That reference is what
// keeps the keys alive between the request that produced them and the request that
// reuses them, and it is what BlockPool.acquire gives up first when the pool runs
// short: a remembered prefix is a speculation about the future while a live
// sequence is not.
type PrefixIndex struct {
	pool *BlockPool

	// entries maps a block's token prefix to the block id holding it.
	entries map[uint64]prefixEntry

	// order records insertion order so eviction can drop the oldest entry. A
	// prefix index with no policy would either grow without bound or evict at
	// random; oldest-first matches the observation that a long conversation's early
	// prefixes are the ones most likely to be reused again.
	order []uint64
}

// prefixEntry is one remembered prefix.
type prefixEntry struct {
	tokens []int32
	block  int32
	// parent is the key of the entry this one continues, or zero with hasParent false
	// when it starts a chain.
	//
	// A prefix is a chain: block k+1 is only reachable by walking from block k, because a
	// match starts at the prompt's beginning and stops at the first block it cannot find.
	// Dropping a block from the middle therefore strands everything after it -- those
	// blocks can never be matched again, yet they keep holding pool memory. Recording the
	// link lets eviction give up the end of a chain and keep the head, which is the only
	// part a future prompt can still reach.
	//
	// Remember cannot derive this from the token runs, because it records one block at a
	// time and two independent prompts can contain the same block. The sequence being
	// prefilled is what knows the order, so the caller passes the parent in.
	parent    uint64
	hasParent bool
}

// maxPrefixEntries bounds the index.
//
// The index costs a hash map entry per remembered block, which is tiny next to the
// block itself, but an unbounded map is still a leak in a server that runs for
// weeks. At the default 16 positions per block the bound covers a 16384-token
// prefix.
//
// That figure used to be described here as "longer than any context this engine
// supports", which is not true: ContextLen comes from the file and LoadConfig puts
// no ceiling on it, so a model trained at 128k is accepted and its second half of
// the prefix simply stops being remembered. The cost is a hit rate rather than
// correctness -- a miss re-runs the prefill -- so the bound is still the right
// trade, and saying what it actually covers is what makes it checkable.
const maxPrefixEntries = 1024

// EnablePrefixCache turns prefix reuse on for the pool and returns its index, creating it
// on the first call and returning the same one after that.
//
// Calling it more than once for one pool would give two indexes competing for the
// same blocks, so the pool keeps the one it was given.
func (p *BlockPool) EnablePrefixCache() *PrefixIndex {
	if p.index != nil {
		return p.index
	}
	p.index = &PrefixIndex{
		pool:    p,
		entries: make(map[uint64]prefixEntry),
	}
	return p.index
}

// PrefixIndex returns the pool's index, or nil when prefix reuse is off.
func (p *BlockPool) PrefixIndex() *PrefixIndex { return p.index }

// Match returns how many leading positions of tokens are already cached, and the
// block ids holding them.
//
// Only whole blocks are reported: the last partial block of a remembered prefix is
// not reusable, because a sequence that attached half a block would then append to
// it and corrupt the other holder's data. Reusing whole blocks only is what makes
// a shared block genuinely read-only until its single owner appends to it.
//
// The returned blocks are not retained: the caller must retain the ones it keeps
// before letting another request run, which PagedKVCache.adopt does.
//
// A block is reported at most once. The key includes the chain, so a repeated block now has its
// own entry and the match continues through it; the guard stays because the index can still hand
// two entries pointing at one block -- an entry is replaced when the same chain reaches the same
// run, and a pool that rewrote a block under two chains would show up here. Two positions aliasing
// one block is the failure worth refusing: the second one's append overwrites the first's keys and
// values in place, inside a block every other holder is reading. Matching less costs a forward
// pass; matching wrongly costs correctness.
func (x *PrefixIndex) Match(tokens []int32) (n int, blocks []int32) {
	if x == nil || len(tokens) == 0 {
		return 0, nil
	}
	size := x.pool.block
	blocks = make([]int32, 0, len(tokens)/size)
	var parent uint64
	for off := 0; off+size <= len(tokens); off += size {
		key := chainKey(parent, hashTokens(tokens[off:off+size]))
		entry, ok := x.entries[key]
		if !ok || !sameTokens(entry.tokens, tokens[off:off+size]) {
			break
		}
		if slices.Contains(blocks, entry.block) {
			break
		}
		blocks = append(blocks, entry.block)
		parent = key
	}
	return len(blocks) * size, blocks
}

// Remember records that block id holds tokens, continuing parent when parent is non-zero.
//
// The run is always exactly one block: a partial block will still be appended to, so its
// contents are not yet a reusable prefix, and the length check below is what refuses one.
//
// parent is the chain key of everything before this run, or zero to start a chain. The caller
// supplies it because only the caller knows which blocks belong together: the index sees one
// block at a time, and nothing here can tell a prompt's second block from an unrelated prompt
// that happens to hold the same tokens. PagedKVCache.rememberFullBlock computes it by folding
// the prompt's earlier blocks, which is the same walk Match performs, so the two agree on what
// a position's key is.
//
// This used to say the parent was "the key returned by the Remember call for the preceding
// block", and there was an exported PrefixIndex.Key to produce one. Remember has never returned
// a key, and Key had no caller in the repository -- the only implementation lives here, behind
// chainRoot -- so the method described an interface that did not exist and was removed.
func (x *PrefixIndex) Remember(tokens []int32, block int32, parent uint64) error {
	if x == nil {
		return nil
	}
	size := x.pool.block
	if len(tokens) != size {
		return fmt.Errorf("llama: prefix index needs %d tokens per entry, got %d", size, len(tokens))
	}
	if err := x.pool.retain(block); err != nil {
		return err
	}
	// The key is the parent's key together with this run's hash, not the run alone. A prompt
	// that repeats a block -- the same sentence over and over -- produces the same run at
	// several positions, and keying on the run alone made those positions overwrite each
	// other. A later request then matched the surviving entry and attached one position's
	// keys and values at another: measured on Gemma 3 270M, 29 nats of logit error that no
	// amount of looking at the text would reveal.
	//
	// The chain makes the key positional for free. Two requests sharing a prefix produce the
	// same parent hashes in the same order, so they still match; the same tokens at a
	// different offset are now a different entry.
	key := chainKey(parent, hashTokens(tokens))
	if old, ok := x.entries[key]; ok {
		// The same chain reaching the same run: the block moved, or this is a re-remember of
		// the same content. Replacing is right here precisely because the key now includes
		// the position -- two entries under one key really are the same prefix position.
		if err := x.pool.release(old.block); err != nil {
			return err
		}
		x.entries[key] = prefixEntry{
			tokens: append([]int32(nil), tokens...), block: block,
			parent: parent, hasParent: parent != 0,
		}
		return nil
	}
	if len(x.entries) >= maxPrefixEntries {
		x.evictTail()
	}
	x.entries[key] = prefixEntry{
		tokens: append([]int32(nil), tokens...), block: block,
		parent: parent, hasParent: parent != 0,
	}
	x.order = append(x.order, key)
	return nil
}

// evictTail gives up one entry that nothing else continues, releasing its reference.
//
// Choosing a tail rather than the oldest entry is what keeps the index useful when the
// pool is short: dropping a block with a continuation strands that continuation, which
// costs the same memory and can never be matched again. A tail costs one block and leaves
// every remaining chain intact.
//
// The oldest tail is preferred among the candidates, so eviction still follows insertion
// order as far as the chain structure allows.
func (x *PrefixIndex) evictTail() bool {
	if len(x.order) == 0 {
		return false
	}
	// An entry is a tail when no other entry names it as parent.
	//
	// `&&` as `||` survives a sweep and is effectively the same: an absent key answers both
	// false (the zero entry has hasParent false), and a present entry without a parent would
	// mark key 0 as having one. Only an entry whose hash is 0 could then be skipped as a tail,
	// and the fallback below still picks the oldest entry, so the eviction stays safe.
	hasChild := make(map[uint64]bool, len(x.order))
	for _, key := range x.order {
		if e, ok := x.entries[key]; ok && e.hasParent {
			hasChild[e.parent] = true
		}
	}
	pick := -1
	for i, key := range x.order {
		if _, ok := x.entries[key]; !ok {
			continue
		}
		if hasChild[key] {
			continue
		}
		pick = i
		break
	}
	// `<= 0` is the same function: pick is either an index or -1, and the arm below assigns 0
	// in both cases, so a found index 0 and the not-found -1 end up the same.
	if pick < 0 {
		// Every entry has a child, which a finite chain cannot satisfy; fall back to the
		// oldest entry rather than reporting no progress.
		pick = 0
	}
	key := x.order[pick]
	x.order = append(x.order[:pick], x.order[pick+1:]...)
	entry, ok := x.entries[key]
	if !ok {
		// Unreachable from this package: order and entries only ever grow and shrink together, so
		// x.order[pick] always has an entry. Remember appends the key in the same call that writes
		// the entry, this function removes it from both, and the loop above skips any key whose
		// entry is absent. What this arm protects against is dereferencing nothing after indexing
		// a key, which is a panic rather than a wrong answer, so the cheap check stays.
		//
		// Returning false is the safe answer rather than a formality: true would tell
		// BlockPool.acquire it had freed a block still held, and the pool would hand that block to
		// two sequences at once. TestEvictTailSurvivesAnOrderKeyWithNoEntry builds the state by
		// writing the struct directly -- legal, and done, because this test is in package llama --
		// and asserts both halves of that answer.
		return false
	}
	delete(x.entries, key)
	_ = x.pool.releaseLocked(entry.block)
	return true
}

// evictOne gives up one entry, reporting whether there was one. It is called from
// BlockPool.acquire with p.mu already held, so the release it performs has to be the
// unlocked form -- release would take the same non-reentrant mutex and deadlock.
func (x *PrefixIndex) evictOne() bool { return x.evictTail() }

// Len returns how many prefixes are remembered.
func (x *PrefixIndex) Len() int {
	if x == nil {
		return 0
	}
	return len(x.entries)
}

// chainKey mixes a block's own hash with its continuation link.
//
// The result identifies a prefix position, not a token run: the same run appearing at two
// offsets of one prompt has two parents and therefore two keys. That is the property the
// index needs, because a block's keys and values depend on the positions its tokens sat at.
func chainKey(parent, own uint64) uint64 {
	// A cheap two-round mix. Callers compare the stored tokens as well, so this only has to
	// spread the values, not resist an adversary. That is also why a sweep finds `+` as `-`
	// unobservable: the mix changes which keys collide, and collisions are resolved by the token
	// comparison rather than by trusting the hash.
	h := parent * 0x9e3779b97f4a7c15
	h ^= own + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2)
	return h
}

// hashTokens hashes a token run with FNV-1a.
//
// FNV is chosen because it is in the standard library, has no dependencies, and its
// collision behaviour is understood: a collision is possible and is handled by
// comparing the tokens, which is why the cost of a better hash is not worth
// paying here.
func hashTokens(tokens []int32) uint64 {
	const (
		offset = 14695981039346656037
		prime  = 1099511628211
	)
	h := uint64(offset)
	for _, tok := range tokens {
		// Mix the four bytes of the id, so a hash sees the token order and not just
		// the multiset.
		v := uint32(tok)
		for range 4 {
			h ^= uint64(v & 0xff)
			h *= prime
			v >>= 8
		}
	}
	return h
}

// sameTokens reports whether two token runs are equal.
func sameTokens(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
