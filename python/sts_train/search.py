"""Search on the env's pool (``sts_env::search``; DESIGN §14; notes/design.md "Learning approach"):
one-step lookahead over every legal action of determinized roots, scored by the value head and
turned into an improved policy with the Gumbel root formulas (Danihelka et al. 2022, "Policy
improvement by planning with Gumbel"): for acting, for policy targets, and as a diagnostic
against the plain policy.

For a root (a live env at a decision) with masked logits ``l`` over its legal actions, every
legal action ``a`` is applied on a determinized clone of the root (the pool: the env's own step,
auto chain, stall rule and caps included); the child's reward ``r(s, a)`` is the combat reward of
its ``events`` with the root's reward state (``h0``, ``paid``), and its value ``V(s')`` is the
value head on the child's observation, bootstrapped unless the child's episode ended for good
(terminated; a child cut by a cap is bootstrapped like the ring's truncations, unless
``cap_terminal`` (``ppo.py --search-cap-terminal 1``, opt-in) makes such a cut an end; one cut by
UNIMPLEMENTED, whose row holds no decision, takes its parent's value, as in ``ppo.py``). Then
``q(a) = r + gamma * V(s')`` and the improved policy is ``pi'(a) ∝ exp(l_a + sigma(q_a))`` with
``sigma(q) = beta * q``: any increasing ``sigma`` keeps the paper's improvement guarantee, and a
scale in the reward's own units (HP / 80, a win 3) keeps equivalent actions equivalent, which
the paper's min-max normalisation over a tree would not. Acting samples ``pi'`` (the Gumbel-max
of ``l + sigma(q)``) or takes its argmax (greedy). With every action evaluated once this is
Gumbel search with ``n = |A|`` simulations at depth one.

**The turn-boundary horizon** (``horizon="turn"``): every root action's line is followed with the
policy's own choice (the argmax of its masked logits) ply by ply until the turn boundary: the
leaf's combat turn number is greater than the root's (the END_TURN ply resolves the end-of-turn
effects, the enemies' turn and the next turn's start, draw included; the env also ends a turn by
itself when END_TURN is the only legal action), or the episode ended. A line still mid-turn after
``max_plies`` takes END_TURN as its last ply (a forced boundary, counted), so every leaf is a
turn start or a terminal state and never a mid-turn state: the whole turn's HP accounting is the
simulator's, and the critic values only turn starts. ``q(a)`` is the line's accumulated rewards
plus ``gamma`` times the value head at a non-terminal leaf. One line per root action: about as
many leaves as the second ply, resolved to the boundary. ``horizon_turns`` N (below; 1 by default)
puts the boundary at the N-th turn start after the root's.

**The combat's end is a boundary too** (act and run episodes, ``sts.episode = "act"`` or
``"run"``): a line whose
child left the root's combat (``scalars.turn`` 0 under a root in combat: the COMBAT_REWARD
decision after a kill, or any later out-of-combat decision) closes there, valued by the critic
at that leaf (the COMBAT_REWARD head values the segment ahead). The second ply (``depth=2``)
likewise expands no child that left combat. In combat episodes a combat's end is the episode's
end, so nothing changes there. Letting a killing line run on into the next fight is a later flag
(docs/research/2026-10-04-stage3-design.md, D3).

**The forced rows** (the env's afterstate nodes, ``"sts": {"afterstate_nodes": true}``, 2026-10-28,
the env's default since 2026-11-01, docs/research/2026-10-28-afterstate-nodes-brief.md §7;
`Lookahead.forced_rows`, read from the env's config as the env reads it, `rewards.afterstate_nodes`): out of combat the env then auto-applies no single-legal decision, so Neow's intro, a forced
map click, a reward screen's lone Proceed, a grid pick's Confirm are decision rows with one legal
action beyond the potion verbs. Such a row is never a root: `forced` (at most one legal action, the
potion verbs apart) takes it out of the macro set and of the combat set, its score stays ``ml`` and
its policy loss is the PPO surrogate (``last_forced``, `unsearched_rows`; `ppo.searched_rows`), its
root value NaN, and the lines step through it by the policy as through any unsearched decision;
``macro/forced_rows`` counts them. Without the flag (``false``) no such row reaches the agent (the env applies
it), so the search of before is unchanged, bit for bit; a reward screen whose only choice beyond
Proceed is a discard (DESIGN §7.3's exception) is searched as before without the flag, and under the
flag acts by the policy too. The bridge's player applies the same rule (`sts_bridge.search`).
Under the env's discard rule (``"sts": {"discard_only_for_waiting_potion": true}``, on by default
since 2026-11-02) a legal discard exists only at such a screen (a reward screen, a shop or Knowing Skull's
ask with a potion waiting at a full belt), so every discard the rule allows at a reward screen with
Proceed alone beside it sits on a forced row: the network decides it, never the search (the count
is `forced`'s; the smallest change that would search them is to count a legal DISCARD_POTION as an
action in `forced` under that rule, which is not built: the user's call).

**Out-of-combat roots: the combat-start horizon** (stage 3; the design's §3.1): a root whose
decision kind is one of the eleven out-of-combat kinds (`MACRO_KINDS`: NEOW, MAP, EVENT,
MATCH_GAME, COMBAT_REWARD, CARD_REWARD, BOSS_RELIC, SHOP, CAMPFIRE, DECK_SELECT, CHEST) and in
``kinds`` (MATCH_GAME never is: "The decision-kind mask" below) is searched with ``macro_k`` (K)
determinizations of its own (or its kind's K: "K by kind" below), each a pool root with a seed of this module's second stream (`pool_roots` with the env repeated K times). Every root
option ``a`` is applied on each of the K roots; then the line follows the policy's argmax (its
masked logits, as the turn horizon does) at every following decision, whatever its kind
(macro decisions met inside a line are taken by the policy, not searched), stepping its own pool
slot in place (``pool_step``: nothing branches below the root option), until the first decision
whose kind is a combat kind (`COMBAT_KINDS`: the next fight's first turn, or a select screen a
relic or power opens at its start), a terminal (ACT_END, a run's VICTORY, death; a run's act
end is not one: its line goes on into the next act), an UNIMPLEMENTED cut, an
engine error, or ``macro_max_plies`` policy plies after the root option (the critic where the
line stands, of that decision's kind). The line's value is
``q_k(a) = sum_t gamma^t r_t + gamma^T V(leaf)``: the trainer's reward rule with the root's
reward state, plus the value head at a non-terminal leaf (the per-kind head under
``--value-heads kind``, which is what the agent returns); an UNIMPLEMENTED cut takes the
parent's value in place of the leaf's (``gamma^t r_t + gamma^(t+1) V(parent)``, the trainer's bootstrap
of such a cut), an engine error the parent's value at the parent's depth (``gamma^t V(parent)``,
the errored step's reward left out, as wave 1's error takes the root's value). Two conventions
differ from the combat lines' at gamma != 1 or with an errored step's reward: the turn horizon
values a leaf closed after wave 1 at ``gamma^t``, one gamma short of its depth, and keeps an
errored step's reward ``gamma^t r_t`` beside the parent's value; the combat code is left as it
is (every run trains at gamma 1). ``q_bar(a)`` is the mean over the K roots, and
the improved score is ``l + beta_macro * q_bar`` (``macro_beta``, ``beta`` by default). **Every
legal option of every searched root is expanded**, whatever its kind (the user's decision of
2026-11-06, notes/design.md "Every macro option searched": until then a DECK_SELECT root with more
legal options than a top-m of 8 expanded the Gumbel-top-8 by the prior and filled the rest with
the root's own value, a fill that mispriced options and was patched by three knobs, all retired
rather than flipped; nothing of them remains, so no root has an unexpanded option and the search
draws no Gumbel noise). An option every one of whose lines errored on the root option's own step
has no searched q: each such line's value is the root's own ``v_root`` (the fallback the combat
roots' errored children take too), so it enters the score at ``l + beta_macro * v_root`` and is
left out of the improved root value ("The improved root value" below).
This holds whatever ``horizon`` is (which is the combat roots' horizon). A root none of whose K
roots could be determinized acts by the policy alone and is flagged in ``last_unsearched``
(``ppo.py`` applies the PPO surrogate to such rows, not the cross-entropy toward its own policy).
With no out-of-combat kind in ``kinds`` (``combat``, the default), none of this runs: the
combat search is the one of before stage 3, its scores unchanged. ``macro_leaf="fight_end"`` lets
a line play the next fight out instead of closing at its first decision, ``macro_max_plies`` counts
the plies out of combat with ``macro_ceiling`` bounding the total, ``macro_prior_temp`` tempers
the prior in the score and ``macro_act_temp`` in the score the action is chosen by (below: "The rollout leaf, the ply
accounting and the prior temperature");
``macro_fights`` N lets a ``fight_end`` line play N fights before it closes (below: "The N-fight
rollout leaf"); ``macro_waypoint`` closes a ``fight_end`` line at the next MAP decision instead of its fight's end
(below: "The waypoint close"); ``macro_fork`` closes it at a MAP fork after its N-th fight or at a new act's first map
choice (below: "The fork close"); ``macro_one_room`` closes it at the first map selection screen after its root's step, whatever
the room between (below: "The one room close").

**Diagnostics** (``last``, logged by ``ppo.py`` under ``search/``; the design's §3.5): the combat
roots' keys as before, and with an out-of-combat kind searched: per decision kind ``kind/<K>/``
the searched roots and their ``q_gain`` (every searched kind, combat ones included), and for the
out-of-combat kinds the options expanded (every legal one), the lines,
the line length (plies, the root option included) mean and max; ``macro/`` the roots, lines and
lengths over every kind, the lines closed at a combat start, at ACT_END, at death, by the ply
cap, by UNIMPLEMENTED, by an engine error, by the env's own caps, or otherwise, at a fight's end
or by the ceiling (``macro/closed/fight_end``, ``macro/closed/ceiling``: 0 under ``combat_start``),
under ``fight_end`` the plies in fights, the lines that played into a fight and those of them that
died in it (``macro/combat_plies``, ``macro/fights_entered``, ``macro/fight_deaths``, and
``kind/<K>/combat_plies``), under ``macro_fights`` N > 1 the fights the lines played into and the
deaths of lines standing in a fight (``macro/fights_played``, ``macro/deaths_in_fight``), under
``to_elite_boss`` the lines closed at an ELITE or a BOSS fight's end (``macro/closed_at_elite_boss``), under
``macro_waypoint`` the lines closed at a MAP node past their fight's end (``macro/closed/waypoint``), the plies from the
fight's end to it (``macro/waypoint_plies``, ``macro/waypoint_plies_max``) and the ceiling's cuts valued at a passed waypoint
(``macro/ceiling_waypoint``), the roots
refused by the determinizer, the world sensitivity (the share of roots with at least two options
whose best option by ``q_k`` differs between two of their K determinizations) and the mean
standard deviation of ``q_k(a)`` across the K roots (unbiased; K >= 2), the seconds of the
search's interleaved part (``macro/s``: the macro and the combat lines together, which
`_interleave` runs in turns; the name predates the split below) and its share of `improve`'s
time, and the split: each line set's turns in the interleave, ``lines/macro_s`` and
``lines/combat_s`` (a set's pool calls, bookkeeping and waits for its own leaves), and
``lines/macro_tail_s`` (the macro set's turns after the combat sets ended). Means are ratios of
sums (`RATIOS`), so `accumulate` and `finish_stats` average them over many calls correctly;
``*_max`` keys aggregate by their maximum.

**Identical leaf rows** (``dedup``; ``ppo.py --search-dedup``, off by default): the K worlds of an
out-of-combat root show the same public observation until something hidden is revealed, so a
macro wave repeats rows. With ``dedup`` 1 each distinct row of a macro wave (every table the agent
reads equal, `graphs.row_groups`: a hash on the device, verified) is evaluated once and its outputs
scattered to its copies; 2 does so in every wave. The pass then differs from the whole batch's by
batch composition alone (float reassociation): the same lines, the same scores up to that noise.

**The profile** (``profile``, a `profiling.SearchProfile`; ``ppo.py --search-profile``): every leaf
pass's sizes, the waits for the GPU by site, the duplicate rows per wave (`profiling`).

**A second ply** (``depth=2``): the ``top_m`` root actions by the Gumbel-perturbed improved score
``g + l + sigma(q)`` (the paper's root selection) whose child goes on get every legal action of
that child expanded in a second wave; the child's improved value ``V'(s') = sum_b pi'(b | s')
q(s', b)`` (its own one-step lookahead, with its own logits and reward state) replaces the value
head in ``q(a) = r + gamma * V'(s')``, and the other root actions keep their one-step ``q``
(the paper's completed Q-values). One more wave and one more network pass per step, over about
``top_m`` times as many leaves as the first ply. ``top_m2`` caps a child's expanded actions:
up to ``top_m2`` of its legal actions, sampled without replacement by the Gumbel-top-k of its
logits (the paper's root sampling, used at the child), the rest completed with the child's
value head (the paper's completed Q-values); 0 expands every legal action.

**bfloat16 leaves** (``amp_leaf``): the leaf passes run in bfloat16 (the trunk's own switch
where the agent has one, else an autocast context); the roots' pass and the training batches
stay float32. The leaf values feed the targets only through ``q``, so the precision lost is a
little noise on the targets, for about a third off the leaf passes.

**Overlap of the pool and the GPU** (``chunk`` on by default under the jagged layout on CUDA;
``groups`` 1 by default): the pool's calls release the GIL and a leaf pass is launched without
waiting (its copy and token count go on a side stream), so the search keeps both busy: a wave
above ``chunk`` rows is expanded and evaluated in chunks; the macro lines and the combat lines
(and with ``groups`` > 1 the combat lines of several sets of envs) run in turns (`_interleave`),
each set waiting only for its own leaves (`Lookahead._actions`). Every line's plies are the same;
chunks and sets give the leaf passes other batches (float reassociation only, the jagged
layout's). With one set and no chunks the order of operations is the one of before.

**The search's host work** (speed track C, docs/research/2026-10-09-speed-plan.md; notes/design.md
"Speed track C as built"): what the search computes is unchanged, bit for bit; what changed is how
much the host does per leaf pass and per ply. C3: a line set's output block is one buffer
(`_Block`, pinned on the CUDA path), each wave laid out table by table for its own rows with the
agent's tables first, so a whole wave's leaf pass is one copy to the device (`graphs.HostBatch`);
a chunk of a chunked wave is still a copy per table. C1: the runner's set-up of a pass (the row
groups, their order, the sizes its one host sync reads) is one compiled function
(`graphs.StaticRunner.setup`). C2: the line bookkeeping is numpy on the host: a wave's leaf
values come back with its actions in the one copy each ply already waited for (`_expand`'s
`_Wave`, `_resolve`), and the lines' returns, discounts and values (`_to_boundary_gen`,
`_to_combat_start_gen`, `_close_lines`) are float32 numpy in the device code's operation order
(each ``a + b * c`` two separately rounded IEEE operations, Python scalars weak), a line closed by
a ply valued when that ply's values arrive; each line set's values go to the device in one copy
where the root actions' ``q`` is written (`_lines_gen`; the mean over worlds is taken there as
before). The roots' values come to the host behind an event at the call's start (`_roots`): the
fallback of the roots' blank and errored children.

**The pool one chunk ahead** (``pool_ahead``; ``ppo.py --search-pool-ahead 1``, off by default; notes/design.md
"The leaf passes' host levers (2026-10-13)"): a wave above ``chunk`` rows is a chain of chunks, each a pool
call (Rust, the GIL released) and its leaf pass's launch (this thread: the set-up, the sizes sync, the
compiled pass's Python wrapper), one after the other on the one Python thread: about 5 + 6 ms of host a
full 8,192-row chunk at K 100, against about 11.6 ms of GPU. With ``pool_ahead`` chunk i + 1's pool call
runs on one worker thread (`_pool_worker`) while this thread launches chunk i's pass, so a chunk costs the
host about the larger of the two (measured at K 100 on a loaded box: 22.1 -> 13.7 ms a full chunk, the search
-21% a step). Speed only, bit for bit: the pool calls keep their order (one worker,
each call submitted after the previous one returned: the same slots and rows), each chunk writes its own
rows of the wave's block (rows ``lo:hi`` of every table; no other chunk's copy reads them), a chunk's pass
starts after its own pool call returned (`_pool_wait`), and the passes go on the stream in chunk order;
nothing calls the env from this thread while a call is in flight (the chunk loop does nothing else), and a
pass that raises waits for the worker's call before the error leaves `_expand`. A wave of one chunk (every
whole wave) runs as before.

**The decision-kind mask** (``kinds``; ``ppo.py --search-kinds``): only roots whose
``scalars.decision_kind`` is in the set are determinized and expanded; every other root keeps the
policy's own scores (``improve`` returns its masked logits there, so a sample of the "improved"
policy is a sample of the policy), and the trainer applies the PPO surrogate to those rows
instead of the cross-entropy target (the mixed loss of notes/archive/m3.review.md item 6). ``combat``
names the four in-combat kinds (COMBAT_TURN, HAND_SELECT, GRID_SELECT, CARD_CHOICE), which is
what every combat run searched before the mask existed; ``COMBAT_TURN`` alone is spellable. A part
``-KIND`` removes a kind from the set built so far (`kind_names`): ``all,-SHOP`` searches every kind
but the shop's.

**Match and Keep is never searched** (`NEVER_SEARCHED`; the user, 2026-10-20: "we never search under
Match & Keep under any circumstance", the event too specialized for this search, a return to it a
module of its own; notes/design.md "Match and Keep is never searched (2026-10-20)", after "The macro
search never runs at Match and Keep" of 2026-10-15, when only the recipes' ``all,-MATCH_GAME`` kept it
out). No mask holds MATCH_GAME: ``all`` (and None, the empty value) is every kind but it; a part adding
it (``MATCH_GAME``, ``combat,MATCH_GAME``) is refused (ValueError); a part ``-MATCH_GAME`` stays
accepted as a no-op, so the recipes, a checkpoint's recorded ``search_kinds`` and a bridge export's
``kinds`` spelled ``all,-MATCH_GAME`` read as before; a set of codes given to `Lookahead` directly
(not through `parse_kinds`) loses MATCH_GAME's code; ``macro_k_kinds`` refuses it as a key
(`parse_macro_k_kinds`); the expert takes only roots the regular search searched (and filters
MATCH_GAME's out besides: "Expert iteration on a slice of roots"). So a MATCH_GAME row keeps the
policy's scores and the PPO surrogate as any row outside the mask, whatever the command, the
checkpoint or the export said; a network trained with ``all`` before this rule searched it, and no
longer does. A macro line that passes **through** a MATCH_GAME decision (a MAP root's line into the
event's room, the event's own EVENT root) plays it by the policy's argmax as it plays every decision
past its root: that is no search root, and the rule leaves it as it was.

**The skip mask** (``improve``'s ``skip``, bool ``[N]``; ``eval.py --search-skip-finished 1``, off by
default; notes/design.md "The eval's skip of finished envs"): rows the caller takes out of the
search's roots (an evaluation's envs whose seeds are done, playing unwanted games). They take the
path of a row outside the decision-kind mask: never determinized or expanded (no combat line, at
any of the K worlds or under the turn horizon, and no macro line), their score is their row of
``ml``, so their action is the policy's argmax or sample, and every root count of ``last`` leaves
them out (its per-row means, ``q_gain``, ``agreement`` and ``target_entropy``, stay over all N
rows, a skipped row counting as an out-of-kind one); ``last["skipped_finished"]`` counts the
skipped rows the mask would have searched (in ``kinds``, with a legal action). The other rows are searched as without the mask, with the same
determinization seeds (drawn per env whatever the masks), but the leaf passes hold fewer rows: their
scores equal the full search's up to float reassociation (batch composition), and where a stream
is drawn per searched root (the second ply's ``top_m2`` noise) or not at all
in a call with no root (the determinization stream) later draws shift. None (the default, and
every caller but that flag's) is the search of before, bit for bit.

**The free-kill penalty at the roots** (``free_kill_penalty`` P; ``ppo.py --free-kill-penalty``, track
FK-3; notes/design.md "The free-kill penalty as built"): the trainer charges ``-P`` at a decision with a
free kill whose action passes it up (`rewards.free_kill_misses`), so a combat root's expanded actions that
would be charged get ``-P`` in their ``q`` (their line's return), under every horizon, after the lines and
the second ply are valued; the root's free-kill words are the env's own observation at the ring slot (it
needs ``"sts": {"free_kill": true}``). Deeper plies are not penalized (an accepted approximation: a line's
later plies and its leaf value carry no explicit charge, though the critic learns the penalized returns),
and the pool's slots never compute the export (`EnvGame::pool_config`: their ``scalars`` 53-56 are 0), so
the search costs what it did. ``last["free_kill_penalized"]`` counts the root actions charged. 0 (the
default, and every evaluation's) leaves the scores as they were.

**The lines take free kills** (``take_free_kills``; ``ppo.py --search-take-free-kills``, off by
default (the user's decision); track FK-3b; notes/design.md "The search takes free kills as built"): under
the turn horizon, at every in-line COMBAT_TURN node (each line's decisions after its root action;
the root keeps the penalty's ``-P`` term; another horizon is refused) the line plays a free kill when the node's free-kill set
is non-empty, the set the env's detector computes (`VecEnv.pool_free_kill`, on the determinized
pool slot itself: consistent there, and nothing reaches an observation): the policy's own choice
when it is in the set, else the set's play with the largest logit, the ply bound's END TURN
included. A kill wins the combat, so the line closes there as a win, and a root action that sets
up a certain kill is valued as one. The probe is cheap where it can be: a prefilter on the hand's
displayed damage against the remaining monsters' HP + block gates the detector (biased toward
running: `free_kill::might_kill`), the policy's own play is judged first, and identical hand cards
once; a skip only means the line follows its policy, as without the flag. ``take_audit`` runs the
full detector at every such node and counts the prefilter's blind spot (``take/audit_blind``: a
kill it skipped; ``take/blind_rate`` of the nodes with a kill). Diagnostics ``take/``: nodes probed,
the detector runs, kills found and taken, the policy's own play free, plays replaced, taken kills
that did not win (a check: 0), the seconds in the probe, the lines that took a kill, the roots with
one, and the targets' and the policy's mass on such root actions (``mass_target``, ``mass_policy``).

**A won combat closes a line** (``close_on_win``; ``ppo.py --search-close-on-win``, on by default there, track
FK-3d; notes/design.md "A won combat closes a line as built"): under the turn horizon, a line whose step wins its
combat closes there, valued by the critic at the next decision plus its rewards, also when that decision is
already another combat's (A20's first Act-3 boss straight into the second's turn 1, where no turn-0 decision lies
between and the line would otherwise play on into the second fight to the ply bound). A closing kill passes no
turn, so it pays no turn cost. Combat episodes are unchanged (a win ends the episode). ``last["closed_on_win"]``
counts the lines. Off (``False``, the search's own default and older checkpoints'): the search of before.

**The combat turn cost** (``turn_cost`` epsilon; ``ppo.py --combat-turn-cost``, track FK-3c): every expanded
step pays ``-epsilon`` for each player turn it passes in combat (`rewards.turns_passed` on the parent's and the
child's ``scalars.turn``, the trainer's own definition), in every combat wave (the roots' children, the turn
horizon's plies, the second ply); a turn-horizon line closed at the next turn's start pays it once, a line that
kills does not, so a settled fight's stall loses to its kill by epsilon. The out-of-combat lines never pass a
combat turn. ``last["turns_charged"]`` counts them. 0 (the default, and every evaluation's) charges nothing.

**The two chains** (``chains``; ``ppo.py --chains semi``, track C2 of
docs/research/2026-10-09-two-stacks-design.md §5; notes/design.md "The two chains as built"): under
``"semi"`` the search prices its leaves as the chains train them. A **macro line** (an out-of-combat
root's) sums the **macro reward** along it (`rewards.make_rule(..., hp_term=False)`: the run reward
without its HP term) and prices its leaf with the macro stack's W, ``agent(obs, stack="macro")``
(W at a combat-start leaf, W at a macro leaf under the ply cap, 0 at a terminal); its in-line
decisions follow the argmax of that same pass's logits. A **combat line** keeps today's rewarder
and the routed leaf passes (whose value is already W at a leaf out of combat) and multiplies the
value of a leaf that left the combat (`_left_combat`: ``scalars.turn`` 0 under a root in combat)
by ``c_w`` (``ppo.py --c-w``); a terminal is 0, a won combat into another combat's decision takes
V there (``close_on_win``), the ply horizon and the second ply value a child that left combat the
same way. The root's ``v_root`` (an errored child's fallback) is
the root's routed value, W at a macro root, as before. The free-kill penalty's root term, the take,
the turn cost, ``cap_terminal``, dedup and the profile are unchanged. ``"step"`` (the default) is
the search of before, operation for operation. ``"semi"`` needs an agent with a macro stack
(`encoding.model`'s ``stacks`` other than ``one``) and the act or run reward. ``macro_hp_scale``
(``ppo.py --macro-hp-scale``; 0, the default, is the macro reward above) gives the macro lines'
reward the HP shaping term ``(HP healed - HP lost) / S`` of the trainer's macro chain
(`rewards.make_rule(..., hp_term=S)`, the one rule object); under ``"step"`` it must be 0.

**K worlds at combat roots** (``combat_k`` K; ``ppo.py --search-combat-k``, default 1: the search of
before, bit for bit; track K; notes/design.md "K worlds at combat roots as built"): with one determinized
world per combat root, a root action's line ends after one sampled draw and one sampled enemy roll,
and the policy target is the softmax of that one world's ``q`` at beta 10, nearly one-hot, so the
expected target over roots is a mixture of one-hot targets rather than the softmax of the expected
value (the Weak-against-attack example of notes/research.ideas.md "Chance nodes at combat roots").
Averaging ``q`` over worlds before the softmax puts a chance node at the root; the lines' in-line
decisions stay the policy's own on public observations, so the determinization's strategy fusion
does not arise. With K > 1 every combat root the determinizer accepts gets K pool roots
(`pool_roots` with the env repeated K times; world 0's seeds are the one draw of before from the
combat stream, for every env whatever the mask, and world w's derive from them by a fixed stride
(`WORLD_STRIDE`, hashed by the determinizer), so a run at K 1 sees the seeds it always saw and the
first K worlds are the same whatever M), every root action's line is followed on each world by
today's rules (the policy's argmax, ``max_plies`` and the forced END TURN, ``close_on_win``, the
take, the turn cost, ``cap_terminal``; the ply horizon's one step), and the action's
``q(a) = mean_k q_k(a)`` over the K worlds' line values; the Gumbel formulas run on that mean as
they run on one world's ``q``, ``v_root`` (the roots' own values, the errored children's fallback)
is unchanged, and the free-kill root term ``-P`` is applied once per action, after the mean. The
second ply (``depth`` 2, the ply horizon) is refused with K > 1 (no run uses it; a rule for it is a
later decision), so ``depth`` 2 at K 1 is the second ply of before. Under ``dedup`` 2 the K worlds'
identical leaf rows (a world is told apart only once a draw or a roll differs) are evaluated once.

**The variance-adaptive expansion** (``combat_k_max`` M; ``ppo.py --search-combat-k-max``, 0 off;
needs M > K and K >= 2; ``combat_k_c`` c, ``--search-combat-k-c``, 2.0, or given as a probability by
``--search-combat-k-flip``, below): after the K worlds' lines,
each combat root's actions get their mean ``q_bar(a)`` (with the free-kill root term, as the target
sees them) and their across-world standard deviation ``s(a)`` (unbiased); with ``a1``, ``a2`` the
two best actions by ``q_bar`` (the default rule; "The expansion's contenders and standard error" below), a root with ``q_bar(a1) - q_bar(a2) < c * sqrt((s(a1)^2 + s(a2)^2) / K)``
(the gap under c standard errors of the difference) is expanded (`combat_k_expand`): M - K more
worlds (worlds K to M - 1 of the same seeds), every one of
its actions' lines followed the same way in a second round of combat lines inside the interleave
(the macro lines keep their turns), and ``q_bar`` recomputed over all M worlds. Two root actions
with the same line value in every world (copies of a card on the same target: the same child in
the same world; `SAME_LINE`) are one action to the rule, so ``a2`` is the best action distinct
from ``a1``: by the letter of the rule such copies have a gap of exactly 0 and would expand nearly
every root. A root with one legal action (or one distinct action), or one the determinizer
refused, is never expanded. The rule reads the K worlds' line values on the host, where the lines
computed them (speed track C2; before it, one more wait for the GPU per call, the profile's
``wait/combat_k_s``, gone with it). Diagnostics ``combat_k/`` (K > 1 only, so a run at K 1 logs
what it did): ``roots`` (the combat roots searched), ``lines`` (K per root action, the expansion's
included), ``expanded`` (the share of roots expanded), ``world_sensitivity`` (the share of roots
with at least two actions whose best action by the per-world ``q_k`` differs between two of their
worlds, the macro diagnostic's definition), ``q_std_best`` (the mean across-world standard deviation of ``q_k`` at the best action
by ``q_bar``), ``q_std`` (the mean over every root action), ``gap_best2`` (the mean gap between the
two best distinct actions' ``q_bar``, over the roots with two); ``last_combat_k`` holds the
call's per-line values (tests). Means are ratios of sums (`RATIOS`).

**The expansion's contenders and standard error** (``expand_rule``, ``expand_se``; ``ppo.py --search-expand-rule``,
``--search-expand-se``; ``"q"`` and ``"unpaired"``, the defaults, are the rule above bit for bit; one rule at combat and
macro roots, `combat_k_fire`; notes/design.md "The adaptive expansion's near-tie test misses the decision's contenders
(2026-10-16)"). **Why:** the decision is the argmax of the improved score ``l + beta * q_bar``, so where the prior favours an
option the real contender can sit third by ``q_bar``, and the rule above then compares two options the decision is not
between (seed 3167DTPMR940J's smith screen: Blood for Blood, the prior's favourite at q 4.036 after three deaths in 60 lines,
lost the argmax to Bloodletting, q 4.159, and the root was not expanded because Bloodletting vs Combust looked decided, gap
0.119 over the threshold 0.095; against Blood for Blood it would have been 0.255). And the options share their K worlds, so
their deviations taken as independent misstate the gap's noise (an option whose lines saw no death has a small deviation,
which shrinks the threshold in exactly its luckiest draws). The contenders:

- ``"q"``: the two best distinct options by ``q_bar``, the margin ``q_bar(a1) - q_bar(a2)`` (the rule above);
- ``"score"``: the two best distinct options by ``key = q_bar + l / beta`` (the score over beta: q units), ``l`` the logit the
  score adds at that root (a combat root's masked logit with ``beta``; a macro root's tempered ``l / T``, T the
  ``macro_prior_temp``, with ``macro_beta``), the margin ``key(a1) - key(a2)``: the decision's own margin; the logits carry
  no sampling noise, so the standard error is the ``q_bar`` difference's alone. Under ``macro_act_temp`` the key keeps the
  target's T, not the acting temperature: the expansion resolves the decision the training target makes (what trains), so
  with T 2 and T_ACT 1 it fires at the target's near-ties, which can be more roots than the acting score's;
- ``"union"``: expanded when the "q" pair fires or the "score" pair does.

The standard error: ``"unpaired"`` ``sqrt((s1^2 + s2^2) / K)`` (above); ``"paired"`` ``sd_k(q_k(a1) - q_k(a2)) / sqrt(K)``, the
unbiased deviation of the two contenders' per-world differences over their shared K worlds (from the same table). Under every
rule `SAME_LINE` copies are one option (the rule's key orders `_best_two`, the per-world values tell copies apart), a root
with one distinct option never expands, and the free-kill root term enters ``q_bar`` before the ranking. **Under "score" a
root the prior decides by a margin no plausible q could overturn never expands** (the margin holds the logits' difference
over beta), so there the expansion refines play (the argmax where it could move), not the targets' ``q`` at such roots.
**The would-fire diagnostics:** with an expansion on, every rule's verdict under the chosen standard error, on the same first
K worlds, is written beside that expansion's own counts at no extra search cost (the lines are the chosen rule's; the roots'
logits come to the host in one copy behind an event at the call's start, `_root_logits`, never a real wait), each class of
root its own family: ``combat_k/expand_would_fire/q``, ``/score`` and ``/union`` with the combat roots' expansion
(``combat_k_max`` M > K), ``macro/expand_would_fire/q``, ``/score`` and ``/union`` with the macro roots' (``macro_k_max``
M > 0) (root counts: over ``combat_k/roots`` and ``macro/roots`` the rules' fire rates from one run; the chosen rule's count
is ``expanded_roots`` but for a root the determinizer refuses the second time). With beta 0 (``macro_beta`` 0 at macro roots) only ``q`` is written. The bridge's search has no adaptive expansion.

**The expansion threshold as a probability** (``ppo.py --search-combat-k-flip P``, the other spelling
of ``--search-combat-k-c``; notes/design.md "The expansion threshold as a probability and the N-turn
combat horizon"): under the normal model (the gap ``D = q_bar(a1) - q_bar(a2)`` an estimate with
standard error ``se = sqrt((s1^2 + s2^2) / K)``, a flat prior on the true gap), the chance that the
second-best action is really the best is ``Phi(-D / se)``, and the rule ``D < c * se`` expands exactly
the roots where that chance exceeds ``P = 1 - Phi(c)``, the one-sided tail probability of ``c``. So
``c = Phi^-1(1 - P)`` (`combat_k_c_of_flip`, the standard library's `statistics.NormalDist`): P 0.2420
is c 0.6999 (c 0.7 is P 0.24196), P 0.1587 is c 0.9998 (c 1 is P 0.15866), P 0.0228 is c 1.9991 (c 2,
the default, is P 0.02275); 0 < P < 0.5 (P 0.5 would be c 0). The search itself works in ``c``
(``combat_k_c``); the trainer derives it from P once, records both (the checkpoint's args, the
run's TensorBoard text and ``summary.json``), and every later reader (`eval.search_kw_of`, the export's
``search`` block with ``combat_k_flip`` beside it) reads the derived ``c``.

**The combat horizon of N turns** (``horizon_turns`` N; ``ppo.py --search-horizon-turns``, default 1:
the turn horizon above, bit for bit; the turn horizon only): a combat root's line closes at the first
decision whose ``scalars.turn`` exceeds the root's by at least N (``turn > root_turn + N - 1``: N 1 is
the next turn's start, N 2 the start of the turn after it), so a line plays the root's turn and the
next N - 1 whole turns with the policy's argmax, the enemies' turns between them resolved by the
simulator. Everything else is the turn horizon's: the combat's end closes a line (the critic at that
leaf, ``c_w`` under ``"semi"``), a terminal, a cut or an error closes it, ``close_on_win`` closes a won
fight into another fight's turn, the take plays free kills at every in-line COMBAT_TURN node, the turn
cost charges each turn a step passes (a line that plays out N turns pays it N times), ``cap_terminal``
as before, the K worlds and the adaptive expansion per line. ``max_plies`` is not scaled with N (the
caller sets it: ``--search-max-plies 16`` for N 2): the ply bound still forces END TURN at the last
ply where legal, so a slow line may close at an earlier turn start than N (a line still in the root's
turn at the bound closes at the next turn's start); at that last ply a line whose step passed a turn
closes there (a turn start, counted in ``at_boundary``), and a line still open after it (END TURN never
legal) takes the critic where it stands, as at N 1. The leaf is a turn start, a combat's end or a
terminal either way. ``depth`` 2 is refused with N > 1 (the second ply runs under the ply horizon,
which has no turns; N > 1 needs ``horizon="turn"``). The out-of-combat lines (the combat-start
horizon) are unchanged.

**The combat search by room** (``combat_hard``; ``eval.py --search-combat-hard "k=64,turns=3,plies=72"``, play time only:
no ``ppo.py`` flag, never a checkpoint's; None, the default, is the search above bit for bit; `parse_combat_hard`;
notes/design.md "The combat search by room as built"): the combat roots fall in two classes by their own row. A root is
**hard** when its fight's room (``scalars.room_kind``) is ELITE or BOSS (`HARD_ROOMS`: the burning elite's room is ELITE,
EMERALD being the map's symbol alone) or its act is 4 (`HARD_ACT`: every fight of the Heart's act); an event's fight
(room EVENT) is hard in Act 4 alone. The hard roots get the spec's K worlds, horizon of N turns and ply bound (the
experiment's K 64, 3 turns, 72 plies over the line), the others the search's own ``combat_k``, ``horizon_turns`` and
``max_plies`` (the experiment's K 64, 2 turns, 48 plies); every legal root action of either class is expanded (the turn
horizon at depth 1: the lines greedy after the root, the second ply's ``top_m`` never read), and each class's lines run
as a line set of their own in the call's interleave (`_lines_gen` with the set's worlds, turns and bound: the hard set on
its own output block, ``g_hard``, after `_partition`'s regular sets), so the two classes' passes are separate batches and
a mixed call's scores equal each class searched alone up to float reassociation (batch composition: the jagged layout's
class of difference; on the CPU with whole waves, bit for bit). *The expansion by class:* each class has its own
variance-adaptive expansion ("The variance-adaptive expansion" above; `combat_k_fire` on the class's first K worlds with
``expand_rule`` and ``expand_se``): the regular class's ``combat_k_max`` M and ``combat_k_c`` c as before, the hard
class's the spec's ``k_max`` (0: none; plain ``k=256`` is K 256 with no expansion) and ``c`` (absent: ``combat_k_c``),
each firing class's root actions getting worlds K_c to M_c - 1 in a second line set with the class's turns and bound
(the two second sets interleaved, each on its class's block), a root action's ``q`` the mean over all its worlds. The
roots' seeds are the stream's as before (world w of env e: its row's w-th, so a class's first K worlds are the same
whatever the other's K or M), the free-kill penalty, the take, the exit term, the charges and the diagnostics apply to
both classes alike; ``last_combat_k`` holds the lines' values as an expanded call's (``q [k, W]`` with NaN past a root
action's own worlds, ``worlds`` per root action, ``expanded``), ``combat_k/*`` the world diagnostics over both classes
(left out where a class has one world; ``combat_k/expanded_roots`` and ``lines`` over both). Per class ``combat_hard/*``
and ``combat_regular/*``: ``roots``, ``root_actions``, ``lines`` (the second set's included), ``plies``, ``at_boundary``,
``forced_boundary``, ``s`` (the class's sets' turns' seconds in the interleave: its pool calls, bookkeeping and waits for
its own leaves, overlapping the other sets', so the classes' seconds do not add up to the wall time), ``q_gain`` and
``agreement`` (`RATIOS`, over the class's roots), ``expanded_roots`` (and ``expanded``, the share: `RATIO_SCOPES`),
``expanded_lines`` and ``expand_would_fire/<rule>``. The macro search and the macro lines are unchanged: the fights
inside a macro line stay the policy's argmax. **Memory:** the lines step in place, one pool slot per line (a root's legal
actions times K per class, times M for an expanded root), and each wave's leaf pass goes in ``chunk`` rows; the live
slots are the lever (``--num-envs``), the pass's batch ``--search-chunk``. Refused with ``horizon="ply"`` and ``depth`` 2.
Unported in the bridge (`sts_bridge.search.unsearchable` refuses it by name).

**Combat lines step in place** (2026-10-10; notes/design.md "Combat lines step in place"): a combat
line branches only at its root action (K worlds times the legal actions of one root, wave 1: clones
of the root, `pool_expand`); every later ply is the policy's argmax, so the line's own slot is
stepped in place (`pool_step`, as the macro lines always were) and the pool holds one state per line
instead of one per ply: a call's slots are the roots, the lines and (the adaptive expansion) the
extra worlds' roots and lines, whatever the horizon's plies. Wave 1 of the second round clones its
new worlds' roots, its later plies step in place. The second ply (``depth`` 2) runs under the ply
horizon, whose lines end at wave 1, so its children are clones of wave 1's as before. Every row is
the one the clone would have had (a clone steps as its parent would: `EnvSlot::copy_episode_from`),
and an in-place wave above ``chunk`` rows goes in the chunks the cloned wave had (`pool_step` takes
slots of any waves, so wave 1's chunks, which are separate pool waves, step in chunks too), so the
leaf passes see the batches of before: the search is bit for bit, on the CPU and on the GPU. The
macro lines keep their whole waves (``split`` False). ``last``'s ``pool_slots`` (the call's slots,
mean per call when accumulated), ``pool_slots_max`` and ``pool_capacity_max`` (the slots that
exist, live or spare: `VecEnv.pool_capacity`, the pool's memory in slots) show it in the trainer's
``search/`` scalars.

**The combat exit term** (``combat_exit``; ``ppo.py --combat-exit const_diff``, ``w`` by default: the
pricing above, bit for bit; notes/design.md "The combat exit term C + W(y') - W(y°) (2026-10-10)";
`sts_train.combat_exit`'s module docs): under ``"semi"`` and ``const_diff`` a combat line's leaf that
left its fight alive (``scalars.turn`` 0 in a combat wave, wherever the module docs above value such a
child: wave 1, the turn horizon's plies, the ply horizon, the second ply) is valued
``C + W(y') - W(y°)`` (``combat_exit_const`` C, 3.0) in place of ``c_w * W(y')``: ``y°`` is the leaf's
row with the ``combat_exit_reset`` items (the potions, their mask bits and the potion items'
claimability; max HP, HP clamped to it; since 2026-10-13 also ``gold``, the gold scalar, and
``deck``, the deck's card rows and ``deck_size``: every item through `ExitSnapshots.ycirc`, nothing
here per item) of its **root env's** pre-fight snapshot
(`combat_exit.ExitSnapshots`: the last macro row before the fight, the same for every line and every K
world of a root). The rows whose y° differs from y' go through one more ``stack="macro"`` pass per
wave **beside their y'** (one batch ``[y'; y°]``, float32 whatever ``amp_leaf``: the trainer's
precision, so the difference carries neither bfloat16 rounding nor the leaf pass's batch
composition), from a pinned host batch launched after the wave's own passes without waiting
(`_exit_pass`); ``W(y') - W(y°)`` comes back in the wave's one copy beside its actions and values, and
the term is ``C + (W(y') - W(y°))`` in `_resolve` (exactly C where y° is y': those rows are not passed
again). A terminal is 0 as before (the Heart's VICTORY, a death: no exit term), ``close_on_win``
(a won fight into another fight's turn) takes V as before, an errored or blank child its parent's
value; the macro lines are unchanged. The Heart's kill (and Act 3's last boss's in a keyless run) is
a terminal under the env's ``"sts": {"run_ends_at_kill": true}`` (the default since 2026-11-03,
`rewards.run_ends_at_kill`; `sts::mod`'s docs "A run-ending kill is terminal"): the killing step pays
the win's ``B`` and the floor's credit and ends the episode. Under ``false`` (the env of before, which
a trace set from before says) the kill's child stands at the done room's Proceed, a MAP row at turn 0
one step short of the end, so the line **left combat alive** there and was priced ``C + W(y') - W(y°)``
(or ``c_w * W(y')``) for the certain ``B + p_floor``: the defect measured in notes/design.md "A run-ending
kill is terminal" (`tools/doors/heartkill.py`). The macro lines likewise: under ``false`` a line through
the Heart closed ``fight_end`` at that row (W there), under the rule ``act_end`` at the kill (its rewards
alone, the win paid). The snapshots are the driver's: the trainer's tracker
(``exit_snapshots``), or the search's own, which the driver updates after every env step
(``exit_snap.observe``; `search_policy` does). ``last`` gets ``exit/priced`` (the leaves priced this
way), ``exit/no_snapshot`` (theirs without a snapshot: y° is y', the term C) and ``exit/pass_rows``
(the exits passed again: twice as many rows, y' and y°).

**The constant alone** (``combat_exit="const"``; ``ppo.py --combat-exit const``, the user's decision of 2026-11-21 for the
fresh lineage, docs/research/fresh-lineage-proposal.md "Settled": "let's go with the constant alone"; `sts_train.combat_exit`'s
module docs "The constant alone"): under ``"semi"`` a combat line's leaf that left its fight alive (wherever the docs above
value such a child) is valued ``C`` (``combat_exit_const``) and nothing else, so the line is its rewards plus ``C``: the
leaf's routed value (W at a row out of combat) is not read, no tracker is built (``exit_snap`` None), no y° and no
``stack="macro"`` exit pass run (`_resolve` writes ``C`` at the wave's ``_left`` rows). A terminal is 0, ``close_on_win``
takes V, an errored or blank child its parent's value, as above; the macro lines are unchanged. Refused with the combat
charges (`combat_charges.check_settings`), the separate W in the exit term (``combat_exit_w_net``: no W difference to price)
and the win-probability mode (``combat_v_net``), each by name; it needs ``chains="semi"`` and ``c_w`` 1
(`combat_exit.check_settings`). ``"w"`` and ``"const_diff"`` are the search above, bit for bit.

**V at the turn starts only** (``v_rows="turn_start"``; ``ppo.py --v-rows turn_start``, the user's decision of 2026-11-21 for
the fresh lineage, docs/research/fresh-lineage-proposal.md "Settled"; ppo.py's module docs "V at the turn starts only";
``"all"``, the default, is the search above bit for bit): the combat critic has targets at the turn starts alone
(`rewards.turn_start`: a fight's first row, a later turn's first row), so a combat line must read V nowhere else. Under the
turn horizon at depth 1 (required: the ply horizon and the second ply value every child, refused) a line reads V where it
closes inside its fight, the first row whose turn exceeds the boundary's (a turn start), or after a kill straight into another
fight (``close_on_win``) that fight's first row (a turn start: the floor changed). One read of the search above is no turn
start: **a line still open after the ply bound** because END TURN was not legal at its last ply (the row after a select
screen's pick; a forced END TURN that opens an end-of-turn choice) took V where it stood. Under the option such a line
**plays on to the turn boundary**, as the win-probability mode's lines do ("The win-probability mode of the combat search"):
past the bound every ply is the bound's own (END TURN where legal, a free kill in its place, else the policy's action; under
``horizon_turns`` above 1 a step that passes a turn closes there) for at most `COMBAT_V_EXTRA_PLIES` (8) plies, and closes by
the rules above, at a turn start. ``last`` gets ``open_at_bound`` (the lines open at the bound, which played on),
``bound_plies`` (their plies past it) and ``open_past_bound`` (the lines still open after them: they take V where they stand,
as before; none is expected, the counter says so). **Left as they are** (rare, flagged in ppo.py's module docs): an errored
child and a blank child (an UNIMPLEMENTED cut) take their parent's value, the parent a mid-turn row in general (none in a
healthy engine: ``errors``); a child cut by a cap is bootstrapped where it stands unless ``cap_terminal`` or the env's
``caps_lose`` (the default) makes the cut an end (the trainer refuses ``--caps-lose 0`` without ``--search-cap-terminal 1``
under the option). The expert's and the staged search's sub-searches inherit the setting; `eval.search_kw_of` passes it on
for a run of the option alone (no key otherwise); the bridge's search has not ported it (`sts_bridge.search.unsearchable`).

**W at the map selection screens only** (``w_rows="map"``; ``ppo.py --w-rows map``, the user's decision of 2026-11-21 for the
fresh lineage: "W(y) is trained only at MAP SELECT nodes"; ppo.py's module docs of that name; ``"all"``, the default, checks
nothing): the macro critic has targets at the map selection screens alone (`rewards.map_select`, the rule `_expand`'s
``select`` is), so a macro line must read W nowhere else. The setting is **a guard**: with an out-of-combat kind searched it
needs ``macro_one_room`` (or ``macro_ahead``, the same screens M floors on) and changes no line. Under the one room close a
line reads W at its close, a map selection screen, and nowhere else: a terminal is 0, the ply cap never closes a line, a
line the ceiling cuts carries its rewards alone, and the combat lines read no W under ``combat_exit="const"`` (which the
trainer requires with the option). **Left as they are** (rare): an errored step takes the value at its parent and a blank
child (an UNIMPLEMENTED cut) its parent's, any row's; an option every one of whose lines errored on its own step takes the
root's ``v_root`` (W at a macro root of any kind) in the score and is left out of the improved root value; a child cut by a
cap is bootstrapped where it stands unless ``cap_terminal`` or the env's ``caps_lose`` (the default) makes the cut an end
(the trainer refuses ``--caps-lose 0`` without ``--search-cap-terminal 1`` under the option). `eval.search_kw_of` passes the
setting on for a run of the option alone (no key otherwise); the bridge's search has not ported it
(`sts_bridge.search.unsearchable`).

**The combat charges** (``combat_charges``; ``ppo.py --combat-charges potions[,gold,max_hp]``, empty by default: the search
above, bit for bit; docs/research/2026-10-19-persistent-charges-design.md; `sts_train.combat_charges`' module docs, which hold
the accounting): under ``const_diff`` a combat line pays its fight's charged changes as the trainer pays them, from its
**root env's** fight (`combat_charges.CombatCharges.state`: whether the fight is charged, which only a **hallway** fight is
(the user's rule, 2026-10-19: elites, bosses, event fights and the Heart are priced by the exit term alone, so their lines
pay nothing here), its potion ids ``P_root`` and max HP, the price table the tracker refreshed at the fight's start and
after each real change: ``price[i] = W(x0 (+) (D_root - i)) - W(x0 (+) D_root)`` per held slot, the **linear** per-unit
prices ``price_gold = (W(x0 (+) (D_root + 20 gold)) - W(x0 (+) D_root)) / 20`` and ``price_max_hp`` likewise for 3 max HP,
each only where the fight can reach such a change (a thief, Hand of Greed, Ceramic Fish; Feed, a Fruit Juice, Darkstone
Periapt; else 0: a card a line generates prices 0 in-line), and ``charged_root``, the fight's charges so far). Per combat wave (`_charge`, beside the turn cost in the step's reward
``r``): a child still in its fight carries the line's charge ``chg``: ``sum_i price[i]`` over the root's held slots ``i``
whose potion is gone or replaced (a use, a discard, a Fairy in a Bottle spent; a potion gained in the line is priced 0),
plus ``price_gold`` times the line's gold change since the root (its steps' events, as the trainer reads them: ``-
escrow_lost - room_gold_x100 / 100 + combat_gold_gained``, carried wave to wave as ``dg``: a thief's escape while another
monster lives, a Hand of Greed kill that leaves the fight going), plus ``price_max_hp`` times the child's max HP minus the
root's (Feed's kill, a Fruit Juice); two changes in one line sum their prices (approximate: the trainer's charges are exact,
a W row per item at each real change). Its step pays ``chg - parent_chg`` (wave 1's parents are the roots: 0; the plies and
the second ply pass their parents' ``chg`` and ``dg``); a child that ended the fight (an exit, a terminal: a death, the
Heart's VICTORY) pays ``-(charged_root + parent_chg)``, the potential back to 0, so over a line that ends the fight the
in-line charges cancel and the exit term (or the terminal's 0) prices the changes, minus what the fight paid before the
root; an errored or blank child pays nothing. A leaf in the fight (V's) keeps the line's charge: the price the critic at the
leaf cannot see. The K worlds of a root share its table; the macro lines are unchanged. The tracker is the driver's (the
trainer's, ``charges``) or the search's own (`search_policy` observes it after every env step, with this search's agent's
``stack="macro"`` pass); the gold item needs the env's ``"sts": {"gold_escrow": true}`` (refused otherwise). ``last`` gets
``charges/line_steps`` and ``charges/line_sum`` (the in-fight steps charged and their sum), ``charges/ends`` and
``charges/end_sum`` (the fight ends paid back and their sum).

**The separate W in the combat exit term** (``combat_exit_w_net``, ``combat_exit_w_scale``; ``eval.py
--search-combat-exit-w-net PATH --search-combat-exit-w-scale X``, ``critic_rows --search-kw``'s keys of the same names: play
time only, no ``ppo.py`` flag, never a checkpoint's; None, the default, is the search above bit for bit; the user's decision of
2026-11-18: "all uses of W should be using the separate W network", the multiplier 4; notes/design.md "The separate W in the
combat exit term (2026-11-18)"): the two places the combat lines read W, the exit term ``C + W(y') - W(y°)`` and the combat
charges' price table (``W(x0 (+) D)`` rows), read a separate win-logit network (`wnet.WNet`'s contract, or a W fit's
checkpoint path loaded once per process, eager float32: `wnet.cached`) in the reward's units, `wnet.ScaledW`: ``W_sep(row) =
scale * sigmoid(z(row))``, float32, so every W difference is ``scale * sigmoid(z(a)) - scale * sigmoid(z(b))`` (``scale *
(p(a) - p(b))`` to the bit for the user's 4, a power of two). The exit pass (`_exit_pass_sep`) puts the same rows as before,
``[y'; y°]`` of the exits whose y° differs, through the separate network in one batch per wave (its own tables; at most
`W_NET_ROWS` rows a pass) and **the policy's own W head is not run for them** (no ``stack="macro"`` pass of the policy at the
exits); the search's own charges' tracker prices with the same `wnet.ScaledW` (its ``w_fn``; x0 kept for the separate W's
tables too), and a driver's tracker must (`combat_charges.CombatCharges.w_fn` a `wnet.ScaledW` of the same network and scale,
or refused: one W for the exits and the charges). Everything else is as above: C (``combat_exit_const``), y° and its resets,
the exits whose y° is y' (exactly C, no pass), the terminals, the charges' accounting, V at the leaves and the policy's logits.
``last`` gets ``exit/w_net_rows`` (the rows passed through the separate W: twice the exits passed). **Refused, by name**
(`_exit_w_setup`; eval.py's messages name its flags): the network without ``combat_exit="const_diff"`` (no W difference to
price: the charges need the term too), the multiplier without the network, the network without the multiplier (no
default), a multiplier that is not a finite positive number, the network beside ``combat_v_net`` (the win-probability mode
values a won fight by its own ``combat_w_net`` and prices no exit), an out-of-combat kind searched without ``macro_w_net``
(the macro lines would still read the policy's own W at their leaves), a network whose tables the pool's block lacks, a
driver's tracker that prices with another W. *What still reads the policy's W head* under the flag: nothing in the combat
lines' values (a leaf in its fight reads V; ``close_on_win`` V; an errored or blank child its root's value, V at a combat
root). The trace sets' recorded columns are not the search's: `critic_rows`' ``W`` column and its ``Gc`` (``w_circ``) stay
the policy's.

**The win-probability mode of the combat search** (``combat_v_net``, ``combat_w_net``, ``combat_rerolls`` N; ``eval.py
--search-combat-v-net PATH``, ``--search-combat-w-net PATH``, ``--search-combat-rerolls N``, ``critic_rows --search-kw``'s
keys of the same names: play time only, no ``ppo.py`` flag, never a checkpoint's; None, the default, is the search above
bit for bit; the user's decision of 2026-11-16, docs/research/2026-11-16-wpost-v-handoff.md "Decided with the user", the
design note docs/research/2026-11-11-combat-wpost-design.md): at **combat roots** a line's value is **a win probability
and nothing else**, read from two networks beside the policy's: V (``combat_v_net``: a win-logit network trained toward W
at the next map selection screen, at turn starts) and W (``combat_w_net``: the separate W network, calibrated at map
selection screens); each a `wnet.WNet`, any module ``net(obs) -> [B]`` logits with its ``tables``, or a fit's checkpoint
path, loaded once per process (`wnet.cached`: the same file given twice, or as ``macro_w_net`` under its one pass per call,
is one network). The macro roots and every other piece of the search are untouched. *The lines are the policy's:* the root
actions, the worlds, every ply and every close up to the ply bound are those of the search without the mode
(tests/test_combat_v_net.py holds them equal line for line); the two networks pick no action. *What leaves the value:*
the step rewards (the HP term, the floors' credit, the win's bonus), the discount, the turn cost, the combat exit term, the
combat charges and the policy network's own V and W: the returns and the leaf values are still computed along the lines
(`_expand`, `_resolve` as before) and **do not enter q**. *A line's value* (`_pw_close`, `_pw_values`), by how it closes:
(1) **at a turn boundary** (the first decision whose turn exceeds the stop turn; at the ply bound's last ply a step that
passed a turn; a fight won straight into another fight's first turn, ``close_on_win``: A20's first Act 3 boss into the
second, whose "next map selection screen" lies beyond the second fight): ``sigmoid`` of V's logit at that row, float32, in
**one pass per line set per call** over the set's closing rows (their tables copied out of each wave's block as the lines
close, `_w_store_add`; identical rows evaluated once, `_w_net_call`: ``macro_w_net_pass="call"``'s machinery), only those
rows; (2) **where it ends the run**: `_p_lines`' end rule, 1 if the Heart was killed there (``ep_stats.heart_killed``),
else 0 (a death, the env's turn and decision caps, a stall, a forfeit, a keyless Act 3 victory); (3) **no value** (NaN:
the world is left out of its root action's mean, nothing is invented) at an engine error and at an UNIMPLEMENTED cut; (4)
**where it wins its fight inside the horizon** (a row out of combat with the episode going on: the fight won, or left by
Smoke Bomb): **the mean of W over N rerolls of the fight's end** (`_reroll_gen`; the user: "re-roll 4 times", N 4 by
default). The rewards are drawn inside the winning step, so the redraw comes before it: the state before the winning
action is rebuilt (the line's own slot was stepped in place past it: its recorded actions are replayed from its world's
root slot, which lives until the call's end, ``pool_expand(root, a0)`` then ``pool_step``; a root action that wins needs
no replay), copied N times with the hidden state redrawn (``VecEnv.pool_fork``), the winning action re-applied in every
copy, and each copy played by the policy's argmax to **the next map selection screen**, where W is read (``sigmoid``, one
pass of W per line set per call), or to the run's end (the end rule). That walk is the one room close's
(`_to_combat_start_gen` and `_p_lines` of a second `Lookahead` built from these settings with ``macro_one_room`` and
``combat_w_net`` as its second W, every copy armed from its first step: "The one room close", "The second W at the one
room close"): a copy whose redraw changes what the winning action does simply plays on (its fight out, then its rewards),
as do the Colosseum's second fight, a boss's chest and relic and the next act's first screen; a copy the walker's ceiling
cuts, or that errors, has no value and is left out of the mean (a line none of whose copies has one has none). *The
seeds* (`reroll_seeds`): copy ``j`` of a line takes a hash of (its root world's determinization seed, ``j``) and of
nothing else: no stream is drawn (``rng_state`` and a play journal's resume are untouched: the combat stream advances by
N a call as before), two calls on the same rows agree, and **every option of a root's world redraws with the same N
seeds** (common random numbers: the reward luck of a world's rerolls is shared by the options that win there, as the
world's own draws are shared by all). ``combat_rerolls`` 0: no redraw (one plain copy in the line's own world, by the same
replay: the copy's winning row is the line's own, byte for byte). Why rerolls at all, when a determinized world gives its
options the same rewards: luck cancels only between two lines that both leave the fight in that world; a line that wins
carries its world's reward luck (2-3 points of W a world at hallways and elites) against a line that goes on and is valued
by V, which has it averaged out; with the rerolls both are the same kind of number. *A line still open at the ply bound*
(END TURN not legal at the bound's last ply, a select screen, or a free kill taken in its place; valued mid-turn without
the mode, where V was never trained) **plays on until it can end its turn** (the user's decision of 2026-11-17): past the
bound every ply is the bound's own (END TURN where legal, a free kill in its place, else the policy's action; a step that
passes a turn closes there) for at most `COMBAT_V_EXTRA_PLIES` (8) plies, and closes by the rules above; a line still open
after them has no value. *A root action's value:* ``q`` is the mean of its worlds' probabilities over the worlds that
have one; an action none of whose worlds has one takes **the mean of its root's other actions' q** (no information: its
score against them is its prior's), 0 at a root with no valued action (the policy acts), and stays out of the improved
root value (``_errored``), as under ``macro_w_net``. *The score* is ``l + beta * q`` as before, its argmax the action:
**``beta`` now multiplies a probability at the combat roots** (the macro side's 80 to 320 is the precedent; 10 was the
reward units'). ``beta`` is the combat roots' scale alone wherever ``macro_beta`` is given (the macro roots' own, which
follows ``beta`` only when None); with an out-of-combat kind searched beside the mode a None ``macro_beta`` is refused, so
moving ``beta`` never moves the macro side's scale. ``last_root_value`` holds probabilities at the combat rows. **Refused,
by name** (`_combat_v_setup`; eval.py's messages name its flags): one network without the other, ``combat_rerolls`` below
0 or without the mode; the exit term (``combat_exit="const_diff"``: pass ``"w"``; eval.py's ``--combat-exit w``) and the
combat charges (pass none), the turn cost, the free-kill penalty and the trainer's bonus and tax setters (terms in the
reward's units); the ply horizon and the second ply; the adaptive expansion (``combat_k_max``, ``combat_hard``'s
``k_max``: margins over every world, in reward units); the expert search; ``macro_async``; ``close_on_win`` False (the
first Act 3 boss's rule above); a schema without ``ep_stats.heart_killed``; combat and act episodes (the value is the
run's); an env without the afterstate nodes (the map selection screen a row); a network whose tables the pool's block
lacks. ``take_free_kills``, K worlds, ``combat_hard`` (its K, turns and bound), ``dedup``, ``amp_leaf`` (the policy's
passes: the two networks run in float32), ``pool_ahead`` and the macro search beside it (its own q, its own
``macro_beta``; the staged search's later stages root no combat row and are built without the mode) compose. *Cost:* per
winning line the replay (its plies before the win, pool calls alone), N copies and their walks (the winning step and a
handful of reward plies each, policy passes), one W row a copy; the pool holds N + 1 more slots a winning line until the
call's end. *Diagnostics* (written under the mode alone): ``combat_v/lines``; ``combat_v/rows`` (the lines valued by V)
and ``combat_v/run`` (the rows its passes ran, the distinct ones), ``combat_v/closed_on_win`` (V at a won row);
``combat_v/won`` and ``combat_v/lost`` (the ends valued 1 and 0); ``combat_v/rerolled`` (the lines that won their fight);
``combat_v/out/{error,unimplemented,open,reroll,act_end}`` (the lines without a value, by why: ``open`` after the extra
plies, ``reroll`` no copy valued; ``act_end`` stays 0) and ``combat_v/unvalued`` (all of them),
``combat_v/unvalued_options`` (the root actions without a valued world); ``combat_v/open_at_bound`` (the lines that played
past the bound), ``combat_v/extra_plies`` and ``combat_v/extra_forced`` (their plies and their forced END TURNs there;
``forced_boundary`` stays the bound's own); ``combat_v/p_sum`` over ``combat_v/p_lines`` = ``combat_v/p_mean``;
``combat_v/s``; ``reroll/lines``, ``reroll/copies``, ``reroll/replay_plies``, ``reroll/walk_plies`` (the copies' steps,
the winning one included) and ``reroll/walk_plies_max``, ``reroll/same_end`` (the copies whose winning step left the
fight, as the line's own), ``reroll/closed/<reason>`` (the copies' closes: ``one_room``, the ends, ``ceiling``,
``error``), ``reroll/w_rows`` and ``reroll/w_run`` (the rows W valued and the rows its passes ran), ``reroll/p_sum`` over
``reroll/p_lines`` = ``reroll/p_mean`` (the copies), ``reroll/q_sd_sum`` over ``reroll/q_sd_n`` = ``reroll/q_sd`` (the
deviation of a line's copies' values, over the lines with two), ``reroll/replay_bad`` and ``reroll/fork_failed`` (a
replay that did not reach the winning row, a copy the determinizer refused: both 0 by construction), ``reroll/s`` (each
line set's seconds from its rerolls' start to their end: the sets' turns interleave, so the sum over the sets counts
overlapping seconds and is no share of the call's wall); with
``combat_hard`` each class's ``left_combat``. With `line_diag` each line's record gains ``how`` (`PW_HOW`), V's logits,
the rows V read and the rerolls' record. Unported in the bridge (`sts_bridge.search.unsearchable` refuses it by name;
communication-mod-notes.md).

**The rollout leaf, the ply accounting and the prior temperature** (``macro_leaf``,
``macro_rollout_rooms``, ``macro_ceiling``, ``macro_prior_temp``, ``macro_act_temp``; ``ppo.py --search-macro-leaf``,
``--search-macro-rollout-rooms``, ``--search-macro-ceiling``, ``--search-macro-prior-temp``, ``--search-macro-act-temp``; their
defaults ``combat_start``, ``all``, 400, 1.0 and None are the out-of-combat search above, bit for bit;
notes/design.md "The rollout leaf, the ply accounting and the prior temperature (2026-10-12)"):

- *The rollout leaf* (``fight_end``): a macro line does not close at the next fight's first decision
  but plays the fight out with the policy's argmax at every decision (END TURN included; the policy's
  own play: no free-kill take, no close-on-win), its slot stepped in place in the same macro waves
  (``stack="macro"``, the routed pass under the W tower with the x0-free critic: ``macro_stack``; and the macro reward under ``"semi"``, so the fight's steps pay the floor credits
  and the Heart's ``B`` and no HP term at ``macro_hp_scale`` 0 (the HP change over S otherwise), as W's chain sums them from x0 to y'; under ``"step"`` the
  run reward with the combat turn cost, as the step chain's reward has it), and closes at the first
  decision after the fight that is out of combat (``scalars.turn`` 0 and not a combat kind: the
  reward screen, or whatever follows a boss kill; A20's double boss plays both fights, which are one
  transition of the macro chain; the Heart's kill and a keyless run's last boss kill end the run at
  the step under the env's ``run_ends_at_kill``, so those lines close ``act_end``, never at a trailing
  Proceed row), valued by the critic there (close reason ``fight_end``). A death in
  the fight closes the line as ``death`` (the terminal's value dropped: the floor credits alone), the
  run's VICTORY as ``act_end``, the env's caps and its stall rule (a stalled fight is lost) as
  before. **Why:** W at a fight's first decision over-prices the fights the policy loses (on the
  floor-7 Lagavulin forks W(x0) was 3.19 for Infernal Blade against P(survive) x E[W(y') | survive]
  2.93, and +1.06 for a skip); the rollout measures the deck-conditional death risk with the
  simulator. ``macro_rollout_rooms="elite_boss"`` rolls out only the fights whose
  ``scalars.room_kind`` is ELITE or BOSS: a line reaching another fight closes at its first decision
  (``combat_start``, W there) as before (``to_elite_boss`` plays every fight: below, "The dynamic
  leaf"). The macro waves go in chunks under ``fight_end``, and at the
  old leaf above `MACRO_WHOLE_MAX` (16,384) rows: a wave at K 100 holds about 10^5 rows, which one
  leaf pass would hold as some 10^7 tokens at once; at the old leaf below that they stay whole (the
  defaults' batches, as before). The chunk is ``chunk`` (``ppo.py --search-chunk``; by default twice the
  compiled runner's graph batch) or `MACRO_CHUNK_ROWS` (8,192) when the agent is not compiled, as in eval.
- *The ply accounting:* ``macro_max_plies`` counts the plies a line takes at decisions out of combat
  (``turn`` 0 under ``fight_end``; every ply after the root option under ``combat_start``, whose
  lines never act in a fight): a line that has taken that many and stands out of combat closes by
  ``cap`` (the critic where it stands); its plies in a fight do not count (a fight is 25-50 plies).
  ``macro_ceiling`` bounds a line's total plies (the root option included, as ``plies`` counts
  them): a line still open there takes the critic where it stands (``ceiling``). The user sets both:
  under ``macro_fights`` 2 (below) a line is about twice as long (two fights of 25-50 plies each and
  the decisions between them; the mean line 24 -> 48 plies in the K-16 smoke), so a ceiling chosen
  for one fight cuts more of N 2's lines; and ``macro_max_plies`` is spent on the decisions between
  the fights too (the reward screens, the map, an event, a shop), so at N 2 the cap closes more lines
  (9 -> 124 a step at K 16 in the smoke). In a fight the env's
  own bounds apply too (the turn cap, the decision cap, the stall rule: ``env_cap``, ``death``).
  ``macro_ceiling`` must be at least ``macro_max_plies + 1``, so under ``combat_start`` it never
  fires: the loop runs over waves while a line is open, and its pool calls, waves and values are the
  ones of the fixed ``macro_max_plies`` loop of before.
- *The prior temperature* (T): the macro roots' improved score is ``l / T + beta_macro * q_bar`` on
  the legal options (illegal ones keep ``l``); the trainer's targets (``softmax(score)``), its action
  (a sample of the score) and the evaluation's (its argmax) all read it, the actions unless the acting
  temperature (next) decouples them. **Why:** the cross-entropy
  toward ``softmax(l + beta * q)`` has the gradient ``pi - pi'``, zero only when ``beta * q`` is
  constant across the options, so a consistent q gap grows the logits without bound (ts_lra's card
  head leads by 8.6 logits after training at T 1, which no q gap in the value's units overrides).
  With the prior tempered, ``softmax(l / T + beta * q)``, the fixed point is ``l = beta * q * T / (T
  - 1)`` (T 2: twice beta times the average gap): the logits take the value's scale, and a state's
  own q gap flips the prior where it exceeds the average gap. The diagnostics compare
  ``l`` with the score (``agreement``: their argmaxes), as before.
- *The acting temperature* (``macro_act_temp`` T_act; ``ppo.py --search-macro-act-temp``; None, the default: the acting
  score is the target score, the same tensor, bit for bit; notes/design.md "The decoupled acting temperature
  (2026-10-20)"): with it set, every searched macro root gets a second row, ``l / T_act + beta_macro * q_bar`` on its
  legal options and ``l`` on the illegal ones (the same ``q_bar``, ``macro_beta`` and legal mask, built as the target's
  row is, a ``torch.where`` on the mask: never by arithmetic on the target's row, whose illegal entries hold ``NEG``),
  and every other row (the combat roots, the rows not searched, a root the determinizer refused, a ``skip`` row) is the
  target's. `improve` still returns the target score (the trainer's ``targets[t]`` is its softmax) and leaves the acting
  score in ``last_act_score``: the trainer samples its action from it, `search_policy`'s ``lookahead`` argmaxes it and
  ``lookahead_sampled`` samples it (so it stays the training's behaviour policy), ``ppo.py --explore-rank improved``
  ranks by it. ``last_act_score`` is `improve`'s returned tensor itself when T_act is None or equals T (nothing
  recomputed). **Why:** T does two jobs at once. In the target, T > 1 bounds the prior's lead so the drafting head can
  move (above). In the behaviour policy, T 2 also flattens the acting distribution: the rollouts take non-greedy macro
  choices, and W, fitted to the rollouts' returns, values that worse policy (notes/research.ideas.md 2026-10-14 "W's
  martingale by floor": 1.4 too pessimistic, the alive-vs-dead gaps at the search's leaves compressed ~30%). T 2 with
  T_act 1 keeps the first job and drops the second: the target tempered, the rollouts acting on ``l + beta * q``. The
  improved root value (``last_root_value``, "The improved root value") is the acting distribution's, the policy W's TD
  targets measure; the expert's rows (``expert``) take the same T_act (their acting rows replace the regular ones as
  their target rows do). The diagnostics ``agreement``, ``q_gain`` and ``target_entropy`` stay the target's;
  ``act_agreement`` (T_act set: wherever ``agreement`` is written, over the same rows) is the share of rows whose acting
  argmax is the network's. T_act must be finite and > 0 (no fixed-point constraint: it only chooses actions). Unported
  in the bridge (`sts_bridge.search.unsearchable` refuses T_act other than 1).

**The N-fight rollout leaf** (``macro_fights`` N; ``ppo.py --search-macro-fights``, 1 by default: the ``fight_end`` leaf
above, bit for bit; notes/design.md "The N-fight rollout leaf (2026-10-13)"): under ``fight_end`` a line that has played
a fight out does not close at the first decision out of combat after it unless that fight was its N-th: it goes on
through the decisions out of combat (the policy's argmax; their plies count toward ``macro_max_plies`` as every ply out
of combat does) into the next fight, plays it out, and so on, closing at the first decision out of combat after its
N-th fight (``fight_end``, W there). A fight is counted where the line reaches its first decision open (``scalars.turn``
from 0 to above 0), whatever its room; two fights with no turn-0 decision between them are one fight, as they are one
transition of the macro chain: A20's double boss, and a Smoke Bomb escape (``events.escaped``) straight into the next
floor's fight at turn 1 (the map's one option auto-applied; 5 of 80,683 fights in the review's count, Act 1 floors 1-5). Every other close is the leaf's of one fight, wherever the line
stands: a death (its rewards alone), a run's VICTORY or an act episode's end (``act_end``, its rewards alone: a line whose
next fight never comes, the act's boss its last), the cap (only out of combat: W where it stands, between two fights
too), the ceiling (the total plies; under ``w_at_x0`` False a line cut in a fight is its rewards alone), an UNIMPLEMENTED
cut, an engine error, the env's caps. The fight's in-line plies never count toward the cap; the ceiling bounds the
total. **Why:** the macro expert's horizon (notes/research.ideas.md "the drafting fixed points and their fixes", item 4:
expert iteration with a deeper search): a draft's worth shows over the fights that follow it, and W after one fight still
prices the rest. N >= 2 needs ``macro_leaf="fight_end"`` and ``macro_rollout_rooms`` ``all`` or ``to_elite_boss`` (below:
"The dynamic leaf"; ``elite_boss``'s hallway fights would close a line at their start; it needs N 1). Per line ``last_macro["lines"]["fights"]`` (the fights it played into;
``entered_fight`` is ``fights > 0``) and ``in_fight`` (whether it stood in a fight where it closed). ``macro/fights_entered``
counts the lines that played into a fight and ``macro/fight_deaths`` the deaths of those lines, wherever they died: at
N 2 also between the two fights (an event's damage, say). ``macro/fights_played`` (the fights the lines played into) and
``macro/deaths_in_fight`` (the deaths of lines standing in a fight) are logged under N > 1 alone (at N 1 they are
``macro/fights_entered`` and ``macro/fight_deaths``), so N 1's diagnostics are the leaf's of before; the lines that
closed after their N-th fight are ``macro/closed/fight_end``.
Unported in the bridge (`sts_bridge.search.unsearchable` refuses N > 1).

**The dynamic leaf** (``macro_rollout_rooms="to_elite_boss"``; ``ppo.py --search-macro-rollout-rooms to_elite_boss`` with
``--search-macro-leaf fight_end --search-macro-fights N``; ``all``, the default, is the search above bit for bit;
docs/research/2026-10-16-option-xattn-design.md §2.4, T4): every fight is played out, as under ``all``, and a line closes at
the first decision out of combat after its N-th fight **or** after its first fight in an ELITE or a BOSS room, whichever
comes first: the hallway fights before the first elite are played through and count toward N. The room is
``scalars.room_kind`` at the decision that ends the fight (the fight's own room), captured by `_expand` into every macro
wave (the root options' and the in-place plies', the adaptive expansion's second line set's too) as ``elite_boss`` captures
it; `_close_reasons` widens the N-fight leaf's ``at_n`` with it (``at_n | room in (ELITE, BOSS)``). The burning elite's
fight counts (its ``room_kind`` is ELITE; EMERALD is the map's symbol alone), an event's fight (``room_kind`` EVENT) does
not: the Dead Adventurer's elite and the Colosseum's Nobs are played through and count toward N without closing the
line, as in the wrapper (a variant closing at the first fight whose encounter is an elite would differ there). Such a
line closes as ``fight_end`` (W there, as at the N-th fight's end), so ``macro/closed/fight_end`` counts it;
``macro/closed_at_elite_boss`` (logged under ``to_elite_boss`` alone) counts the ``fight_end`` lines whose closing fight was
in an ELITE or a BOSS room, the N-th fight's included, so ``macro/closed/fight_end`` minus it are the lines that stopped
after N hallway fights (per line ``last_macro["lines"]["at_elite_boss"]``). Every other close is the N-fight leaf's. At
N 1 every fight's end closes its line anyway: the lines, values and scores are ``all``'s at N 1, bit for bit (the
diagnostics add the counter). **Why:** a draft's worth shows by the next elite or boss; measured on the Book root, 3.3
fights and ~100 plies per line against 3.9 and 123 for the flat four-fight leaf. The rule is the seed scripts' wrapper of
`_expand` and `_close_reasons` (runs/analysis/2026-10-15-losing-seeds/root20/root20_dynamic.py), ported. ``w_at_x0`` False
takes it (no line closes at a fight's first decision); the expert takes it from ``--expert-macro-rollout-rooms`` (the run's
rooms by default). Unported in the bridge (`sts_bridge.search.unsearchable` refuses it).

**The waypoint close** (``macro_waypoint``; ``ppo.py --search-macro-waypoint 1``, ``eval.py --search-macro-waypoint``; False,
the default, is the search above bit for bit; notes/design.md "Waypoint W (W_wp) and its edge (2026-11-02)"): W's domain
moves to the **waypoints**, the MAP decisions (the map screen before every room, a row under the env's afterstate nodes) and
y', the first COMBAT_REWARD decision after each fight. Under ``macro_leaf="fight_end"`` a line that meets its fight-end close
condition (its N-th fight's end under ``macro_fights``, or an ELITE or a BOSS fight's end under ``to_elite_boss``) does not
close there: it goes on with the policy's argmax at every decision (the reward screen's picks, Proceed) to the **first MAP
decision at or after that row** and closes there (``waypoint``, W there; the fight-end row itself when it is a MAP node, as
after a Smoke Bomb escape). MAP decisions a line passes *before* its close condition close nothing. The terminals keep their
closes (``death``, ``act_end``, the env's caps, ``error``, ``unimplemented``, ``other``). *The cap:* a line reaching
``macro_max_plies`` out of combat runs on to the next MAP node and closes there as ``cap`` (W there; the counter keeps its
meaning: the lines the cap ended); standing at a MAP node when it reaches the cap it closes right there, as before. *The
ceiling* (``macro_ceiling``) stays the hard bound: a line it cuts is valued at the **last waypoint it passed** (its rewards up
to that row and W there: `_to_combat_start_gen` records the return, the discount and W at every waypoint the line passes,
the MAP nodes and each fight's y'; ``macro/ceiling_waypoint`` counts them), and one that passed none carries its rewards
alone (plus the floor refund's lost value in a fight, as the x0-free rule prices such a cut), whatever ``w_at_x0``.
**``macro_waypoint_map``** (``ppo.py --search-macro-waypoint-map 1``, on whenever ``--w-rows waypoint`` is under this close
(under the one room close it stays off: that close has no fallback), the user's
refinement of 2026-11-05: W(y') enters no target but the combat exit's; False, the default, is the fallback above bit for
bit): the ceiling's fallback is the **last MAP node** the line passed, never a fight's y' (`_wp_rows` marks the MAP nodes
alone), a line that passed no MAP node its rewards alone; the fork close's fallback alike; recorded in the checkpoint
(`eval.search_kw_of`), both engines. ``macro/ceiling_waypoint_yprime`` counts the ceiling's cuts whose line passed a y' after
its last MAP node (what the fallback of before values at y'; under the switch they fall back to the MAP node before, when
there is one) and ``macro/ceiling_waypoint_map`` those standing at a MAP node, whatever the rule. A
running line that enters another fight before a MAP node (the Colosseum's second fight, an event's) plays it out and goes
on. The rule is one turn per ply (`_wp_close`: the fight-end closes into runs, the runs at a MAP node closed; `_wp_rows`:
the rows at a waypoint), applied by the lockstep walker and the asynchronous engine alike (`MacroAsync._after_wave`,
`launch`: the finish-everything mode stays lockstep bit for bit). **Why (the user):** W interpretable and easier to manage:
it values settled states (the deck after a pick, not the menu); the exit term C + W(y') - W(y°) is unchanged (y' and y° are
waypoints); the search's leaves move from y' to the next MAP node; the refit's W rows are the waypoints (``distill_train
--w-rows waypoint``). **Refused:** without ``macro_leaf="fight_end"``; with ``macro_rollout_rooms="elite_boss"`` (a running
line entering a hallway fight would close at its first decision, no waypoint); where an out-of-combat kind is searched without
the env's afterstate nodes (`forced_rows`: a single-legal map screen is auto-applied there, so the MAP node may not be a row).
Diagnostics: ``macro/closed/waypoint``; ``macro/waypoint_plies`` (= ``waypoint_plies_sum`` over the ``waypoint`` closes: the
plies from the fight-end row to the MAP node, the reward screen's) and ``macro/waypoint_plies_max``;
``macro/ceiling_waypoint``; per line ``last_macro["lines"]["waypoint_plies"]`` (the plies past its fight's end, the cap's
runs included) and ``["waypoints"]`` (the waypoints it passed: a ``waypoint`` close's node is not counted, a ``cap`` or
``ceiling`` close standing at a waypoint counts it, recorded before the stop, so ``macro/ceiling_waypoint`` counts such a cut
too, its fallback the standing value). Under
``to_elite_boss`` ``macro/closed_at_elite_boss`` and ``["at_elite_boss"]`` then count the lines whose close condition was
met at an ELITE or a BOSS fight's end (closed at the MAP node after it, or ended on the way). The expert search takes the
base's setting (``settings``).
Unported in the bridge (`sts_bridge.search.unsearchable` refuses it; communication-mod-notes.md).

**The fork close** (``macro_fork``; ``eval.py --search-macro-fork 1``, play time only: no ``ppo.py`` flag, never a
checkpoint's; False, the default, is the search above bit for bit; notes/research.ideas.md "IDEA (the user, 2026-10-29):
df260" and notes/design.md "Waypoint W (W_wp) and its edge", "The fork close as built"): df260, "deep, until fork". Under
``macro_leaf="fight_end"`` every macro line ends at a MAP decision, never at a fight's end nor at y': it plays every fight
it meets out (the dynamic leaf's ELITE/BOSS close is replaced: ``macro_rollout_rooms`` must be ``all``) and closes with W
at a MAP decision when **(a)** it has fought at least ``macro_fights`` fights (N, the experiment's 4: the fights it played
into, every one over by the time it stands at a map screen) **and (b)** the node is a fork, at least two map choices
(``choices``: the legal actions beyond the potion verbs, read from the pool's own mask of that row), **or (c)** the
row's act is past its root's (``scalars.act`` against the root's row: a new act's first map choice, whatever the count,
so the act boss's fight and its boss relic lie inside the line; a root at the boss relic screen or the boss's reward
screen closes at the next act's first map screen, a few plies on). A corridor's MAP node (one choice) and a fork before
the N-th fight close nothing; a death, the run's VICTORY, an act episode's end, the env's caps, an UNIMPLEMENTED cut and
an engine error keep their closes. *The cap* (``macro_max_plies``) never closes a line under the switch (its plies out
of combat are still counted); *the ceiling* (``macro_ceiling``, the experiment's 1,000) is the one bound: a line it cuts
is valued at the last waypoint it passed (the waypoint close's record and fallback, `_wp_rows`: a MAP node or a fight's
y'), its rewards alone when it passed none (the floor refund's lost value in a fight, as the x0-free rule). The rule is
one turn per ply (`_fork_close`: the fight-end closes stay open, the forks' and the new acts' MAP rows close), applied by
the lockstep walker (`_to_combat_start_gen`, given each line's root act) and the asynchronous engine alike
(`MacroAsync._merge` at wave 1, `_after_wave`, `launch`; the finish-everything mode stays lockstep bit for bit). **Why
(the user):** between forks the route is forced, so a line that stops mid-corridor asks W to price fights no decision can
avoid; fork to fork compares like with like. **Composition:** ``macro_fights`` keeps its meaning as the fights before a
close may come (its N-th fight's end no longer closes anything by itself); ``macro_rollout_rooms`` ``to_elite_boss`` and
``elite_boss`` are refused (the switch replaces the first and the second's hallway-fight leaf at x0 has no waypoint);
``macro_waypoint`` with it is refused (two close rules for one line); it needs ``macro_leaf="fight_end"`` and, where an
out-of-combat kind is searched, the env's afterstate nodes (`forced_rows`: the MAP node a row). Close reason ``fork``
(`FORK`); diagnostics ``macro/closed/fork``, ``macro/fork_plies`` and ``macro/fork_fights`` (`RATIOS`: the ``fork``
closes' plies and fights per such line), ``macro/fork_act`` (the closes by the act rule), ``macro/ceiling_waypoint`` and
the line length as before; per line ``last_macro["lines"]["fork_act"]`` and ``["waypoints"]`` (``waypoint_plies`` stays 0:
no run to a node). The expert search takes the base's setting (``settings``). Unported in the bridge
(`sts_bridge.search.unsearchable` refuses it by name; communication-mod-notes.md).

**The one room close** (``macro_one_room``; ``eval.py --search-macro-one-room 1`` at play time and, since 2026-11-21, the
trainer's ``ppo.py --search-macro-one-room 1``, a checkpoint's setting then, which `eval.search_kw_of` reads: the fresh
lineage's small teacher, whose macro lines "play the fight out and read W at the next map screen" (the user's decision,
docs/research/fresh-lineage-proposal.md "Settled"); False, the default, is the search above bit for bit; the user's design of 2026-11-10, "the one room search",
docs/research/2026-11-10-one-room-fastgen-handoff.md task 1: "apply the option, then play the next room greedily and stop at
the next MAP selection screen"; notes/design.md "The one room close as built"): a macro search whose lines are one room long.
*The map selection screen:* the decision kind MAP covers two screens under the env's afterstate nodes, the **map selection
screen** (the dungeon map with its reachable nodes: its legal actions are the CHOOSE_OPTION actions, one per node, a
corridor's single node included, and the potion verbs) and a **done room's Proceed row** (a room in its COMPLETE phase with
the Proceed button shown: CONFIRM alone beside the potion verbs; after a campfire's option, a card grid (the smith's, a
purge's), the boss relic and, rarely, a reward screen; an event, a shop and a fight's reward screen lead to the map
selection screen with no such row; 834 of 5,311 MAP rows, 15.7%, in random play of act episodes, the reviewer's probe of
2026-11-10). The rule reads the first alone: a row is a map
selection screen when it is out of combat (``scalars.turn`` 0), of the kind MAP, and its own mask holds a legal
CHOOSE_OPTION action (`_expand`'s ``select``, read from the pool's mask of the row as the fork close reads ``choices``); a
Proceed row is passed like any other forced row. *The rule:* under ``macro_leaf="fight_end"`` a line applies its root's
option, plays on with the policy's argmax as every macro line does, and closes with W at **the first map selection screen
it stands at once it has left its root's own**, whatever came in between: a fight played out and its reward screens, an
event, a shop, a campfire, a treasure room, their Proceed rows, or just the rest of a reward screen. *Leaving the root's
screen* (per line, ``armed``; `_line_armed`, `_arm`): a line whose root is not a map selection screen is armed from the
start, so a root option that leads straight to one closes there at wave 1 (a reward screen's Proceed; a COMBAT_REWARD or
CARD_REWARD root closes at the map screen right after its rewards, a CAMPFIRE root at the map screen after its Proceed
row, a BOSS_RELIC root, every option of it, at the next act's first map selection screen, Neow's at the run's first); a
line whose root is a map selection screen is armed by the first map choice it takes (a CHOOSE_OPTION action at a map
selection screen: the travel), its root option or a later greedy one. (The flag's general turn, `_arm`: at a map
selection screen it becomes whether the line took a map choice there, elsewhere it is carried; under this close a line
closes at its first armed screen, so only the arming matters. Under the waypoint and fork closes the flag closes nothing
and serves the waypoint log's ``room`` alone.) So a potion verb at a MAP root, which stays on that
screen, does not close there: its line goes on by the policy from the same screen, takes the policy's map choice, plays
that room and closes at the next map selection screen, one room ahead like the travel options beside it (closing at once
would value it at the step's reward plus W of the root's own screen, a horizon of nothing against their one room). No line
closes at a fight's end nor at y'; a fight met before the close is played out, every one of them (an event's fight, the
Colosseum's two, A20's double boss); a death, the run's VICTORY, an act episode's end, the env's caps, an UNIMPLEMENTED
cut and an engine error keep their closes. *The cap* (``macro_max_plies``) never closes a line under the switch (its plies
out of combat are still counted) and *the ceiling* (``macro_ceiling``) is the one bound, as under the fork close; a line
the ceiling cuts carries **its rewards alone** (the floor refund's lost value in a fight, as the x0-free rule prices such
a cut): nothing a line passes before its close is a fallback, neither a Proceed row nor a fight's y' (`_wp_rows` marks
none), the fork close's fallback under ``macro_waypoint_map`` when no MAP node was passed. The value is today's
``ret + W(leaf)`` in the macro reward's units (``macro_w_net`` changes the units: "The second W at the one room close" below). The rule is the fork close's
machinery with its condition replaced (`_fork_close`: the fight-end closes stay open, every armed open row at a map
selection screen closes; no fight count, no fork, no act rule), applied by the lockstep walker (`_to_combat_start_gen`,
given each line's ``armed`` flag after its root's step) and the asynchronous engine alike (`MacroAsync._merge` at wave 1,
`_after_wave`, `launch`; `_OpenLines.armed` and ``sel``; the finish-everything mode stays lockstep bit for bit). **Why (the
user):** W is asked for one thing, the worth of standing at a map selection screen, one room ahead: the shortest line that
ends on W's own domain, the cheapest macro search, and the first rung of the horizon ladder ("The waypoint log" below: the
same worlds valued at map selection screen 1, 2, ... and at the full close). **Composition:** it needs
``macro_leaf="fight_end"`` and ``macro_rollout_rooms="all"`` (``to_elite_boss`` and ``elite_boss`` are refused: the switch
replaces the first's close, and the second's hallway fights would close a line at their start); ``macro_waypoint`` and
``macro_fork`` beside it are refused (two close rules for one line); where an out-of-combat kind is searched it needs the
env's afterstate nodes (`forced_rows`: the map screen a row). **``macro_fights`` is not read** (it has no meaning here:
every fight before the close is played, whatever N; a checkpoint's recorded N is accepted and changes no line, no value,
no close and no column of the line table, ``in_fight`` included: `_fork_close` takes a line out of its fight at every
fight's end; at N > 1 the N-fight leaf's two extra counters ``macro/fights_played`` and ``macro/deaths_in_fight`` are
still written); ``macro_waypoint_map`` is accepted and reads nothing. Close reason ``one_room`` (`ONE_ROOM`); diagnostics
``macro/closed/one_room`` (with an expert search also ``expert/macro/closed/one_room``: the two keys this build adds to
every search's diagnostics, 0 with the switch off) beside the line length (``macro/line_len``), ``macro/fights_entered``
and ``macro/combat_plies`` as before, ``macro/closed/fight_end``, ``/waypoint``, ``/fork`` and ``/cap`` 0; per line
``last_macro["lines"]["reason"]``, ``["fights"]`` (0 for a room without a fight), ``["in_fight"]`` (False at a
``one_room`` close) and the waypoint record's ``["waypoints"]`` and ``["waypoint_plies"]`` (both 0: a line records no
waypoint). The expert search takes the base's setting (``settings``). Unported in the bridge
(`sts_bridge.search.unsearchable` refuses it by name; communication-mod-notes.md). **The other close rules are
unchanged:** the waypoint close and the fork close's act rule still close at any MAP decision, a Proceed row included
(measured on this rule's first build, which closed at any MAP row too: 53 of 74 lines from BOSS_RELIC roots stood at the
Proceed row after the relic, in the old act, before the next act's map selection screen; every line from a CAMPFIRE root
and from a smith's grid likewise). Whether those rules should read the screen too is the user's call.

**The second W at the one room close** (``macro_w_net``; ``eval.py --search-macro-w-net PATH``, ``critic_rows --search-kw``'s
key ``macro_w_net``: play time and the labeller only, no ``ppo.py`` flag, never a checkpoint's; None, the default, is the
search above bit for bit; the user's test of 2026-11-11, docs/research/2026-11-11-wnet-leaf-brief.md; notes/design.md "The
second W at the one room close as built"): under ``macro_one_room`` (or ``macro_ahead``, the same close M floors ahead: "The
floors ahead close" below) a **second network** whose output is a win logit (`wnet`:
a W fit's checkpoint, a copy of the policy's network fine-tuned with its W head's output the logit of P(the run kills the
Heart); given as a `wnet.WNet`, any module ``net(obs) -> [B]`` logits with its ``tables``, or a path, loaded once per
process) values every line at its one room close, and **the macro q is a win probability and nothing else**. *The lines
are the policy's:* the options, the worlds, every ply and every close are those of the one room search without the switch
(the policy network's leaf pass still drives the lines; the second network picks no action). *The rows:* on each macro
wave the rows the one room close closes there (armed, at a map selection screen, the episode going on, no error:
`_fork_close`'s rows, known before the wave's values are, since a line's ``armed`` flag after a step depends on its row
before and its action alone) are copied out of the wave's block and passed through the second network, **they alone**
(`_expand`'s ``w_armed``, `_w_net_rows`: one extra pass per wave on that subset, in float32 whatever ``amp_leaf``,
launched with the wave's leaf pass and read with its values, ``wz``). *One pass per call* (``macro_w_net_pass="call"``, a
speed setting: ``eval.py --search-macro-w-net-pass``, ``critic_rows --search-kw``; ``"wave"``, the default, is the passes
above): the closing rows' tables are kept on the host as the waves close them (`_w_store_add`) and the line set's walker
passes them through the second network once, when its last line has closed (`_w_net_call`): the rows' identical copies
evaluated once (`graphs.row_groups`, verified bit for bit: the K worlds of an in-room root close at one map selection screen,
nothing hidden having happened before it, so about a fifth of a call's rows are distinct), the distinct rows in passes of
at most `W_NET_ROWS`. The same function on the same rows; the logits differ from the per-wave passes' by float32 rounding
alone (another batch: other padded lengths and matrix shapes; under TF32 matmuls off, PyTorch's default and so eval.py's and
critic_rows' own processes: ``ppo.py`` turns them on process-wide, and there the two differ by ~1e-3), which is why it is a
setting and not the rule; ``macro/p_net_run`` counts the rows the call's pass ran. A network given as a path is then loaded
with its trunk and tower compiled on CUDA (`wnet.load_wnet`'s ``compiled``: float32 still, the same rounding class). Measured
2026-11-11 (notes/research.ideas.md "The round's wall time"): the per-wave pass is an eager forward whose launch costs the
host ~15 ms whatever its rows, ~40 times a call, 60% of the self-play labelling's wall. *A line's value* (`_p_lines`): ``sigmoid(logit)``
where it closed ``one_room``; where its close **ended the run**, 1 if the Heart was killed there (``ep_stats.heart_killed``)
and 0 otherwise: a death, the run's end without the Heart (a keyless Act 3 VICTORY), the env's turn and decision caps, a
stall, a forfeit, every end the evaluation counts as no win; and **no value** (NaN: the world is left out of its option's
mean, nothing is invented) where it ended another way: the ceiling's cut (``macro_ceiling``; a search bound, not an
outcome), an engine error, an UNIMPLEMENTED cut (the blank children), an act episode's end without the Heart (outcome
ACT_END: the run would go on; none in run episodes). No other close exists under the one room close (the fight's start and
end, the cap, the waypoint and the fork never close a line there). The macro rewards (``ret``), the discount, the floor
refund and every value of the policy network's own W and V (the leaf values, the roots' ``v_root`` fallback of blank and
errored children, the ceiling's pricing) are still computed along the lines and **do not enter q**. *An option's value:*
``q_bar`` is the mean of its worlds' probabilities over the worlds that have one; an option none of whose worlds has one
(every line cut, errored or blank) takes **the mean of its root's other options' ``q_bar``** (no information: its score
against them is its prior's; the place ``v_root`` held in the units of before), 0 at a root with no valued option (the
score is then the prior alone: the policy acts), and is not ``valued`` (out of the improved root value). *The score* is
``l / T + macro_beta * q_bar`` as before, ``macro_beta`` now multiplying a probability (the play test's 80); the macro cutoff
(``macro_delta``) reads the same q, so a delta above 0 is in probability units; the improved root value
(``last_root_value``, the trace's ``v_root``) is ``sum_a pi'(a) q_bar(a)``, a probability at the macro roots. **The combat
roots are untouched:** with a combat kind searched beside the switch their lines keep V, ``beta`` and their rules (a root
is of one class, so no score mixes the units; ``last_root_value`` then holds reward units at combat rows and probabilities
at macro rows). **Refused, by name:** without ``macro_one_room`` or ``macro_ahead``; the adaptive expansion at macro roots
(``macro_k_max`` > 0: its margins are over every world, in reward units; K by kind is taken); ``macro_async`` (the trainer's engine: only the
lockstep search, the one play time and the labeller run, is built); the expert search. *Records:* the line table gains
``p`` (the line's probability, NaN where left out), ``w_logit`` (the network's logit at a ``one_room`` close, NaN elsewhere)
and the log's ``outcome`` and ``heart_killed``; ``q_k`` (the trace set's per-world values, search.parquet's q columns) holds
the probabilities, NaN at a world left out (as at an errored line before), and the policy rows' ``q`` their means; the
search kw (the manifest's ``policy.search``) names the network by its path. *Diagnostics* (written under the switch
alone): ``macro/p_rows`` (the lines valued by the network: ``macro/closed/one_room``, ``macro/closed/ahead`` under
``macro_ahead``), ``macro/p_net_rows`` (the rows passed through it: the same number; under ``macro_w_net_pass="call"`` the
closing rows, and ``macro/p_net_run`` the rows its one pass ran, the distinct ones), ``macro/p_won`` and ``macro/p_lost``
(the ends valued 1 and 0), ``macro/p_out`` and
``macro/p_out/{ceiling,error,unimplemented,act_end,other}`` (the worlds left out, by why; ``other`` stays 0),
``macro/p_unvalued`` (the options without a valued world), ``macro/p_sum`` over ``macro/p_lines`` = ``macro/p_mean`` (the
valued lines' mean probability). Unported in the bridge (`sts_bridge.search.unsearchable` refuses it by name;
communication-mod-notes.md).

**The floors ahead close** (``macro_ahead`` M, an integer >= 1; ``eval.py --search-macro-ahead M``, ``critic_rows --search-kw``'s
key ``macro_ahead``: play time and the labeller only, no ``ppo.py`` flag, never a checkpoint's; None, the default, is the
search above bit for bit; the user's framing of 2026-11-11; notes/design.md "The floors ahead close as built"): **a line
closes at the first map selection screen whose floor is at least its root's floor + M, or at the run's end.** *The floor*
is ``scalars.floor``, the game's ``floorNum`` (``AbstractDungeon.java:1855``: +1 per room entered): Neow is 0, every map
travel raises it by one, and so does the step into an act's boss chest (the room after the boss's rewards, where the
BOSS_RELIC decision and the next act's first map selection screen stand: floors 17 and 34), into A20's second Act 3 boss
(51) and into the room after it (52: Act 4's first map selection screen with the keys); it never changes otherwise. So
every floor's decisions end at a terminal state or at that floor's map selection screen, **except the floors that have
none** (an act's boss's: 16, 33, 50, 51; the Heart's, 56; a Secret Portal's boss room): the test is ``>=`` so a line
whose closing floor has no screen closes at the next floor's that has one. *What M 1 plays:* a root in a room (a reward
screen, a campfire, an event, a shop: floor f) passes its own floor's map selection screen (floor f: no close), takes the
policy's travel, plays the next room and closes at that floor's screen; a map selection screen root (floor f) plays its
option's room and closes at floor f + 1's screen, **the one room close exactly** (line for line, bit for bit: the one room
close is "0 ahead" for a root in a room and "+1" for a map root); a campfire before an act's boss plays the boss fight,
its rewards and the boss relic and closes at the next act's first map selection screen (floor 17 >= 16), or at the run's
end (after Act 3 without the keys; both Act 3 bosses at A20); a BOSS_RELIC root (floor 17) passes the next act's first
screen (its own floor's) and plays that act's first room; Act 4's last roots play the Heart to the run's end. *The
machinery* is the one room close's with the condition replaced (`_screen_close`: `_fork_close`'s turn, each line's
``close_floor``, its root's row's floor + M, in the walker; the wave's ``floor_at``; no ``armed`` flag is read): every
fight on the way is played out, no line closes at a fight's end, at a Proceed row nor at the cap, the ceiling is the one
bound and a line it cuts is its rewards alone (left out under the second W). Close reason ``ahead`` (`AHEAD`, appended:
``macro/closed/ahead`` joins every search's diagnostics, 0 when off, and ``expert/macro/closed/ahead`` beside an expert
search; the bridge's list and `wp_edge.REASONS` follow, so `wp_edge`'s ``reasons`` records gain ``"ahead": 0``;
`eval.search_kw_of`'s dict gains ``macro_ahead: None``, so a lookahead trace set's recorded search and production id
differ from one made before, as when ``macro_one_room`` and ``macro_w_net`` landed). **The
values** are the one room close's: ``ret + disc * W`` at the closing screen in the macro reward's units, or, under
``macro_w_net``, the second network's win probability there and the terminal rule ("The second W at the one room close":
the closing rows alone pass through it, `_expand`'s ``w_floor``). **The ceiling:** a +1 line holds up to a whole boss
floor (at A20 Act 3 two boss fights), so eval.py's and critic_rows' searches take at least `AHEAD_CEILING` plies under the
switch unless a ceiling is given (`eval.search_kw_of`: the larger of the run's own and 1,000, a run's higher ceiling never
lowered). **A `Lookahead` built directly keeps the ceiling it is handed, 400 by default** (a line of 398 plies was seen in
8 games at M 1: notes/design.md): a script that builds one passes ``macro_ceiling=AHEAD_CEILING``. A line the ceiling
cuts is counted ``macro/closed/ceiling`` and is its rewards alone (the floor refund's lost value in a fight); under the
second W it has no value and its world is left out of its option's mean (``macro/p_out/ceiling``). **Composition:**
``macro_leaf="fight_end"``, ``macro_rollout_rooms="all"``, the env's afterstate nodes where an out-of-combat kind is
searched; refused beside ``macro_one_room``, ``macro_waypoint``, ``macro_fork`` (two close rules), ``macro_async`` (the
lockstep search alone is built) and ``macro_one_world`` ("One world for world-independent lines" below: built on the one
room close alone, its joins and its line table on that close's armed lines; and a +M line always enters a new room
before its close, by a map travel or, from a boss's rewards, by the step into the boss chest, which reads its world, so
the rule would free no option: the signature's guarantee would hold over the longer line, there is just nothing for it to
save); ``macro_fights`` is not read; ``macro_waypoint_map`` is accepted and reads nothing; the
waypoint log is taken (its ``floor`` column is each record's row's floor; its ``room`` keeps the one room count). The
expert search takes the base's setting. **The speed settings** compose as under the one room close (tests/test_ahead.py):
``macro_w_net_pass="call"`` keeps the rows the floor test closes and passes them once a call (a root's worlds have played a
room by their close, so few of those rows are copies: the pass runs nearly all of them, where the one room close's ran a
fifth); ``macro_one_pass`` beside the second W is the tower-less stack here too (a line reads the policy's logits alone);
``pool_ahead``, the pinned play-time search, ``critic_rows --tuned`` and ``--root-values routed`` read nothing of the close
rule. Unported in the bridge (`sts_bridge.search.unsearchable` refuses it by name; communication-mod-notes.md).

**The world check** (``macro_world_check``; `Lookahead`'s keyword alone: no flag, never a checkpoint's nor
`eval.search_kw_of`'s; False, the default, reads nothing and is the search above bit for bit; with it on the roots, worlds,
lines, values, scores and picks are unchanged too: it only reads; the evidence for the user's design "one world for
world-independent lines", docs/research/2026-11-11-one-world-phase-a.md): under ``macro_one_room`` in the lockstep search
(``macro_async`` and the adaptive expansion at macro roots are refused beside it) each macro call records, per root option,
whether its line could have been played in one world instead of K. *The signature* (`VecEnv.pool_world_sig`, the engine's
``sts_engine::world``: a digest of everything a determinization resamples, every RNG stream's state among it, and a count
of the marked reads of it) is read at each line's determinized root slot after `_macro_setup` and at the line's own slot
once the line set has closed (a line's slot is stepped in place and stands at its close). *Per line:* ``unchanged`` (its
two words equal its root's: the line drew from no stream, re-created none, read no hidden structure) and ``same`` (its
plies, its close reason and its closing row are those of its option's world-0 line: every observation table of the row,
its ``mask``, and the ring's ``terminated``, ``truncated``, ``outcome``, ``error_code``, ``events`` and, at an episode's
end, ``ep_stats``, byte for byte: the closing rows are copied out of the waves' blocks as the lines close, wave 1's, a
ply's and the ceiling's alike). *Per option* (``last_macro["world_check"]``, numpy, the options in `_macro_setup`'s
order): ``env`` and ``action``, ``kind`` (the root's decision kind), ``worlds``, ``rows`` (its lines' plies summed: the
line rows the pool stepped for it), ``flagged`` (every one of its worlds' lines ``unchanged``), ``flagged0`` (world 0's
line alone: what a one-world fast path would test), ``identical`` (every line ``same``), ``moved`` (bool ``[options,
fields]``: the signature's components, ``fields`` naming them, that differ between a root and its line on any world: which
stream, which structure, which kind of read), and for a **miss**, an option ``flagged`` and not ``identical``,
``misses`` (a list of dicts: the option, the first differing world and all of them, the first differing table, its flat
element and the two values, and the **cause** from the lines' trails, each wave's row fingerprints (a fold of the row's own
``hashes`` table) and actions: ``world_read``, the same actions led to different rows, a read of the world the signature
did not see, the miss proper; or ``policy_flip``, the two lines stood at identical rows and took different actions, the
policy's evaluation giving one row two argmaxes at a near tie: identical rows of one wave in two chunks, or of two waves,
go through different passes, whose logits differ in rounding. A flip is no read of the world: a one-world line is then one
of the argmaxes the K worlds mix).
*Counts* into the call's diagnostics (``la.last``, under the switch alone): ``macro/wc_options``, ``macro/wc_flagged``,
``macro/wc_flagged0``, ``macro/wc_identical``, ``macro/wc_flagged_identical``, ``macro/wc_miss`` with its split ``macro/wc_miss_read`` (the bar is
0) and ``macro/wc_miss_flip``,
``macro/wc_rows`` and ``macro/wc_rows_flagged`` (the line rows of all options and of the flagged ones), and
``macro/wc_rows_saved`` (the flagged options' rows on their worlds past the first: what one world for those options would
not step). The check costs a copy of every closing row and two pool calls a line set; it is a diagnostic, not a setting.

**One world for world-independent lines** (``macro_one_world``; ``eval.py --search-macro-one-world 1``, ``critic_rows
--search-kw``'s key ``macro_one_world``: a speed setting as ``macro_one_pass``, ``pool_ahead`` and ``macro_w_net_pass`` are,
never a checkpoint's; False, the default, is the search above bit for bit: no pool call, nothing allocated; the user's
design and decisions of 2026-11-11, phase B of docs/research/2026-11-11-one-world-phase-a.md): under ``macro_one_room`` in
the lockstep search at a fixed K, an option whose line reads nothing of its determinized world is played in **one world
instead of K**. *The rule:* an option's line set is world-independent when its **world-0 line's world signature at its
close equals its determinized root's**, both words (`VecEnv.pool_world_sig`, "The world check" above: the root's slot read
after `pool_roots`, the line's own slot read where it stands at its close, before the pool is cleared): the line drew
from no stream, re-created none (a re-creation counts) and read no hidden structure, so the same line from every other
world is the same byte for byte. Such an option (*flagged*) takes **world 0's line for all K worlds**; every other option
runs its worlds 1..K-1 too. Measured under the labelling search (phase A, 2,076,111 options at K 32): 79% of the options
are flagged, world 0's line said what all 32 said on every one, and the flagged options' other worlds are 53.5% of the
line rows. *The shape* (`_macro_gen`; `_ow_first`, `_ow_second_gen`), chosen to add almost no lockstep waves (a wave costs
the host milliseconds whatever its rows, a walk is as long as its longest line, and only a MAP root's lines are long):
(1) `_macro_setup` as before: all K worlds of every root determinized with the seeds of before, so a world that runs is
the world of before; (2) the **first line set**: world 0 of every option, and worlds 1..K-1 of the options the rule is not
*offered*: those of roots whose decision kind is in `ONE_WORLD_ALL_KINDS` (MAP, BOSS_RELIC, EVENT, NEOW, CHEST: never or
rarely flagged, and long; a scheduling choice only, correctness never depends on the list), and those of a root **any of
whose K determinized root slots is stopped** (`VecEnv.pool_stopped`, read of all K slots of the other roots: a
determinization's own regeneration can stop one world's game alone, an engine error at its first step, which that
world's root signature does not show and world 0's line cannot speak for); (2b) **the early options** (`_ow_early`),
read right after the first set's root wave: an offered option whose world-0 child's signature has *already moved at the
root's own step* (opening the merchant's screen, a purchase under the Courier, a room whose event pre-rolls: the marks
never go down, so it cannot be flagged later; or whose root step errored) starts its worlds 1..K-1 at once, in a second
root wave on a block of its own (``g_ow``), its rows behind the first wave's (`_ow_merge`); (3) **the walk, with its
joins** (`_ow_joiner`, `_to_combat_start_gen`'s ``join``): the other offered options' worlds 1..K-1 stand in the walk as
placeholder lines (closed from wave 1, never stepped), and after every ply the world-0 lines of the options still
waiting are read: one whose signature has moved makes its option *late* (a card grid whose confirm draws, a card pick in
a boss's room that travels on to the boss chest, a purchase the policy follows with one that draws) and its other worlds
**start at that ply**, a root wave whose rows join the ply's wave, walked on with the rest; one that closed unmoved makes
its option flagged (a world-0 line whose step errored or that closed on an engine error is never flagged: a stopped
game's step is marked in the signature, a panic's broken slot may move nothing, so the flag is checked beside it); (4)
after the walk the options still waiting (their world-0 line closed at the root wave, or the ceiling stopped it) are
read once more, and one that is not flagged then runs its other worlds as a **second line set**, a walk of its own: the
schedule's safety net (no such option can exist while the joins run: it would have joined at the ply that moved it);
(5) **the K-world line table assembled** before `_macro_finish` (option-major, worlds ascending, K lines an
option): a flagged option's K lines are copies of its world-0 line (value, plies, close reason, error flag, fight counts,
``in_fight``, the waypoint record, the episode end and the W logit), so `_macro_finish`, ``last_macro``, ``q_k``, the
search trace and every reader see the shapes of before and, at a flagged option, K equal values. *Numerics* (the user's
call, 2026-11-11, on a pick-change check): the lines that run are the K-world search's lines on the same worlds, but
their rows go through the leaf passes in **other batches** (the first set is smaller, a late option's other worlds
ride later waves), the float32 rounding class of ``macro_one_pass`` and ``macro_w_net_pass="call"``; and where the
policy's argmax flips between identical rows of one option's worlds (one flagged option in 800,000 at K 32: phase A's
two misses, both ``policy_flip``) the K-world search averages two lines and one world plays one of them. With a policy
that is a function of the row alone the values, the scores and the picks are those of the K-world search bit for bit
(tested: test_one_world.py). *The second W* (``macro_w_net``): under ``macro_w_net_pass="wave"`` every wave passes its
own closing rows (a joined root wave's with it); under ``"call"`` the one pass runs once, when the walk's last line has
closed (per line set: once more if the second set runs), and a flagged option's closing row is stored once, not K
times. *Diagnostics:* the counters that mean **work done count what ran**:
``macro/lines``, ``macro/plies``, ``macro/combat_plies`` and their ``kind/<K>/`` splits (so ``macro/line_len`` is the mean
length of the lines run), ``macro/p_net_rows`` (the closing rows passed or stored: no longer ``macro/p_rows``) and
``macro/p_net_run``, the pool's rows and the profile's; the counters **of the line table count the K-world table**, a
copied line as the line it copies: ``macro/closed/*``, ``macro/line_len_max``, ``macro/fights_entered``,
``macro/fight_deaths``, ``macro/p_rows``, ``p_won``, ``p_lost``, ``p_out*``, ``p_sum`` and ``p_lines``,
``macro/world_differs``, ``macro/q_sd_*`` (a flagged option's K values have deviation 0), ``kind/<K>/options`` and
``line_len_max``. One counter of closes is **not** the table's: ``macro/closed_forfeit`` (the env's key forfeit: training
configs alone) is counted where a line's step closes it (`_close_reasons`), so it counts the lines run, a flagged
option's forfeit once, while ``macro/closed/other``, which holds the same lines, counts it K times. New, under the switch alone: ``macro/ow_options`` (the options offered to the rule), ``macro/ow_flagged``,
``macro/ow_lines_saved`` (the lines not run: K - 1 per flagged option), ``macro/ow_rows_saved`` (their plies: the rows the
pool did not step), ``macro/ow_early_lines`` and ``macro/ow_late_lines`` (the early and the late options' other worlds: the
lines the rule did not free), ``macro/ow_join_waves`` (the root waves that started late options inside the walk: the waves
the schedule adds, beside the early one), ``macro/ow_second_lines`` (the second set's lines: 0 while the joins run) and
``macro/ow_stopped_roots`` (the roots played in every world for a stopped slot); ``last_macro["one_world"]``: per option
``env``, ``action``, ``kind``, ``offered``, ``early``, ``late``, ``flagged``, and per line of the table ``ran``. (The trainer's paying-row counters, ``key_bonus_rows`` and the
like, count the paying steps of the lines run, as the other work counters; never set at play time.) **Refused, by name:** without ``macro_one_room`` (so beside ``macro_ahead``, which names it); ``macro_async`` (the
engine frees a line's slot before the set's end); the adaptive expansion (``macro_k_max`` > 0) and K by kind
(``macro_k_kinds``); ``macro_world_check`` (it needs all K worlds); ``macro_wp_log`` and the expert search (the copy of
their records is not built); an env whose game has no world signature. At K 1 it does nothing. The waypoint and fork
closes and the dynamic leaf cannot stand beside ``macro_one_room``. The combat roots are untouched (every step in a fight
is marked). Unported in the bridge (it refuses ``macro_one_room``).

**The staged macro search** (``macro_staged``; ``critic_rows --search-kw``'s key ``macro_staged``, a JSON object of the
settings below, ``{}`` their defaults: play time only, no ``ppo.py`` nor ``eval.py`` flag, never a checkpoint's nor
`eval.search_kw_of`'s; None, the default, is the search above bit for bit: no object built, no stream touched; the user's
design of 2026-11-15: the stages of the screen-then-confirm labeller, the kit's
``runs/analysis/2026-11-12-deep/deep_label.py``, at every macro decision of a game as it is played): each searched
out-of-combat root goes **stage 1 -> (if sent) the screen -> (if a challenger leads) the confirmation**, and the game
plays **the policy's greedy action unless a switch is confirmed**. The plain search at K 384 over every option to +3
floors (the play that scored 95.4%, 2026-11-13: ``runs/analysis/2026-11-13-play/play2048.sh``) spends nearly all its lines
at roots where it keeps the policy's pick; the stages spend the deep worlds where a cheap search says a switch may be there. *Stage 1* is this `Lookahead` itself, the search its own
settings give (the production search of a self-play round: K 32, the one room close, one world, the W network, beta 320),
run by `improve` as at every call, the combat roots' search with it; its q is ``q_bar`` at every legal option of the
root (`q_legal`). **Its own argmax is never played.** *Greedy* g is the argmax of the root's masked logits (the first
index at a tie: what the policy alone plays). *The gap* of a root is ``max over its other legal options a of q[a] - q[g]``
(float64 arithmetic on stage 1's float32 q; ``-inf`` at a root with no other option). *The send rule:* a root is **sent**
iff ``gap > cut`` (``cut``, 0.0004322528839111328 by default, in q's units: with the W network a win probability; the
labeller's fixed ``--gap-cut`` of rounds r2 and r3) or its decision kind is one of ``send_kinds``
(``MAP,SHOP,EVENT``) in an act of 1..``send_acts`` (2). *The leaders:* the root's other legal options in the order of
stage 1's score ``l / T + macro_beta * q`` (the search's own float32 row), highest first, ties by the action's index; the
first ``leaders`` (3) of them. *The screen:* greedy and the leaders, each on ``screen_k`` (64) worlds, lines to the floors
ahead close at ``screen_ahead`` (3), scored ``l / T + screen_beta * q`` (``screen_beta`` 1280); the **challenger** is the
leader with the largest score among those with a searched q (the first of the leaders' order at a tie); it **leads** when
its score is above greedy's. *The confirmation* (where a challenger leads; the last stage): greedy and the challenger on
``confirm_k`` (384) fresh worlds to ``confirm_ahead`` (3), scored with ``confirm_beta`` (320: the user's settings for
play; the labeller confirmed on 256 worlds with 1280); the switch is **confirmed** iff the challenger's score is above
greedy's, strictly (the labeller's test: a tie stays with greedy, whatever the two actions' order). *Acting:* g unless
the switch is confirmed, then the challenger. *Two test
switches:* ``send``: ``rule`` (above), ``all`` (every root of stage 1 is sent) or ``none`` (none: the play is the policy's
at every macro root, the combat search untouched: the run with the macro kinds off, action for action);
``screen``: ``on``, or ``off``: a sent root goes straight to the last stage **over all its legal options** and acts by
the argmax of its scores (the first index at a tie: the plain search's own rule, not the confirmation's strict test; an
option other than g is counted ``confirmed``), so ``send=all, screen=off`` is, action for action, the plain search whose ordinary settings are the last
stage's K, floors ahead and beta (tests/test_staged.py holds both, on the CPU; on the compiled CUDA path the same lines
go through the same batches, but in another order of passes, the batch-shape numerics that part two runs of one search
there: critic_rows' module docs "What a resume gives"). *The later stages' searches* (`Staged`): a `Lookahead`
each on the same env, built from this one's settings with the stage's ``macro_k``, ``macro_ahead`` and ``macro_beta``,
the floors ahead close in the place of this search's close rule (``macro_one_room``, ``macro_waypoint``, ``macro_fork``
off), every world of every option (``macro_one_world`` off, which the +M close refuses; no K by kind, no expansion, no
world check, no waypoint log), ``macro_ceiling`` the larger of this search's and `AHEAD_CEILING` (`eval.search_kw_of`'s
rule under the +M close), and everything else this search's: the policy and its leaf passes, the W network (the same
object), ``macro_w_net_pass``, ``macro_one_pass``, ``pool_ahead``, the reward rules and the roots' reward state
(`_share_state`). A stage runs through `_improve_call` with every other row skipped (so it roots no combat decision) and
**the option mask** (``options``: the root's legal options the mask holds are expanded and no other, on the worlds the
unmasked call would give them; `_macro_setup`), one call a stage over all the call's roots of that stage, after this
search's own call has cleared the pool. *The streams* (`Lookahead.rng_state` holds them all, so a play journal's resume
is exact wherever the plain search's is): **each stage draws N x its K seeds from its own macro stream at every call,
with a root or without** (a plain search draws at every call), and the last stage's `Lookahead` is built with this
search's ``det_seed``: its worlds are the ones a plain search of that seed and of its settings draws, which is all the
alignment ``send=all, screen=off`` needs. Stage 1 and the screen take streams of their own (seeded from ``det_seed`` and
`STAGED_SALT`: this search's ``macro_rng`` is replaced at construction), so no stage's worlds are another's: a
challenger is never confirmed on the worlds that made it lead. The combat roots' stream is untouched. *What a call
reports:* `improve`'s returned scores, `q_legal`, ``last_macro`` and ``last_root_value`` are **stage 1's** (so a
lookahead trace set's ``pi``, ``q``, ``v_root`` and search table at a macro row are the production search's of a round,
from which the send rule and the leaders can be recomputed offline as the labeller's plan does; no column is added);
``last_act_score`` holds the acting rows: at a root of stage 1 the policy's own row ``ml`` unless the switch is
confirmed there, then the confirmation's scores at its two options and ``NEG`` elsewhere (the challenger's the larger);
with the screen off the last stage's scores at every legal option wherever it ran (the plain search's rows). So the
set's ``action`` at a searched macro row is g or the
confirmed switch, and ``pi``'s argmax there need not be the action (as under an acting temperature). **The statistics
of the target describe stage 1, not the play:** ``q_gain``, ``agreement`` and ``target_entropy`` (and
``act_agreement``, written where an acting temperature is set: it repeats ``agreement`` here), ``macro/moved_sum`` and ``macro/override_sum`` (with
their shares: the roots where stage 1's own argmax differs from the prior's, an argmax that is never played),
``kind/<K>/q_gain_sum`` and the improved root value (``last_root_value``, the trace's ``v_root``) are computed from
stage 1's scores and q as without the switch; what the play did at the macro roots is ``staged/confirmed`` (the roots
where it left the policy's pick) over ``staged/roots``. ``pool_slots`` is stage 1's call's and ``pool_slots_max`` the
call's peak over the stages. *The record*
(`Staged.last`, numpy, per root of stage 1 of the last call; None at a call without one): ``envs``, ``kind``, ``act``,
``g``, ``legal``, ``prior`` (``l / T``), ``q`` and ``score`` (stage 1's), ``gap``, ``by_gap``, ``by_kind``, ``sent``,
``leaders`` (``[R, leaders]``, -1 past a root's own), ``challenger`` (-1: none), ``led``, ``status`` (`STAGED_STATUS`
codes) and ``action``; ``screen`` and ``confirm``, each None or the stage's ``envs`` with ``options``, ``q``, ``score``
and ``valued`` ``[r, 256]`` (the options expanded, their mean W, their scores, those with a searched q). *The outcomes*
(``status``): ``not_sent``; ``stay_noled`` (sent, no challenger led the screen); ``stay_led`` (the last stage ran and
kept greedy: with the screen on, a challenger led and the confirmation said no); ``confirmed``; ``bad`` (a later stage
could not judge the root: its determinizer refused it, or greedy has no searched q on the screen's worlds; greedy is
played; none expected: the determinizer refuses a state, never a world). *Diagnostics* (``last``, per call, written at
every call under the switch): ``staged/roots`` (stage 1's roots) and ``staged/<outcome>`` for each, ``staged/sent``,
``staged/sent_gap`` and ``staged/sent_kind`` (the roots sent, and those among them the gap and the kind name),
``staged/screen_roots``, ``staged/screen_lines``, ``staged/screen_plies`` and ``staged/confirm_*`` likewise (each stage's
roots, lines and line rows; stage 1's are ``macro/lines`` and ``macro/plies``), ``staged/refused``, ``staged/s``,
``staged/screen_s``, ``staged/confirm_s``, ``staged/pool_slots_max``, and each later stage's own ``macro/*`` sums at the
calls it ran under ``staged/screen/`` and ``staged/confirm/`` (its closes, the W network's rows, the worlds left out).
`search_policy` sums the counts over a play (`Staged.totals`: ``staged_totals()``, critic_rows' summary and final line)
and words them for the play's progress line (``progress()``). *Refused, by name:* without an out-of-combat kind
searched; a leaf other than ``fight_end`` or rollout rooms other than ``all`` (the +M close's needs); ``macro_async``; the
expert search; the macro cutoff (``macro_delta`` above 0: the rules read the raw q); an acting temperature other than
the prior's; ``lookahead_sampled`` (`search_policy`: the rule is no distribution); the trainer's annealed bonuses
(`Staged.run`: they are not passed on). **Against the labeller** (what its rules are here, where `Lookahead`'s differ):
the worlds are this process's streams' (the labeller's are keyed by the root's game seed and decision; both give the
screen and the confirmation distinct worlds, unrelated to stage 1's); the lines are `Lookahead`'s macro lines (the
policy's argmax through the search's own leaf pass, its batches, stack and ``amp_leaf``; the labeller's take the tuned
bfloat16 routed pass of `fastgen`), their bound ``macro_ceiling`` plies with the search's own count; a stage's option
value is the mean over **that option's own** valued worlds (the labeller's confirmation takes the worlds valued for both
options: the two differ where the ceiling or an error leaves a world of one option out); the scores are the search's
float32 ``l / T + beta * q`` with ``l`` the masked logit (the labeller's are float64 with ``prior_logp``, the same
difference between two options up to rounding), and the screen's and the confirmation's tests on them are the
labeller's own, strict (the argmax with its first index at a tie is the screen-off switch's alone, which the labeller
has no stage for); an option none of whose worlds is valued holds its root's other
options' mean in the last stage's scores (`_macro_finish`: between two options the prior's order, greedy, then decides;
in the labeller a confirmation without a world valued for both is not confirmed); every root stage 1 searched is judged,
one with an option without a valued world too (its q there is the root's other options' mean; the labeller's table
leaves out a root with a NaN q); the leaders' order reads this search's ``macro_beta`` (the labeller's ``--beta1``, 320:
the production stage 1's); the cut is a setting, not a round's
quantile; a line that ends the run is valued by `_p_lines` in both. Unported in the bridge
(`sts_bridge.search.unsearchable` refuses it by name).

**The waypoint log** (``macro_wp_log``, with ``macro_wp_sink``, ``macro_wp_tables`` and ``macro_wp_obs_base``; `Lookahead`'s
keywords alone: no flag, never a checkpoint's nor `eval.search_kw_of`'s, and **no driver outside the tests yet**: the
horizon ladder's script builds its own `Lookahead` with them; False, the default, records nothing and is the search above
bit for bit; with it on the lines, values, scores and diagnostics are unchanged too: it only reads; the user's "horizon
ladder" test, the handoff's task 1): under any ``fight_end`` close rule that tracks MAP nodes (``macro_waypoint``,
``macro_fork``, ``macro_one_room`` or ``macro_ahead``; refused otherwise), ``last_macro["wp_log"]`` (an `AsyncBatch`'s
``macro["wp_log"]`` in
the asynchronous engine) holds one record for **every MAP decision each macro line stands at**, from wave 1 on (the rows of
a macro wave with ``scalars.turn`` 0, the kind MAP and the episode going on, no error: `_expand`'s ``wp_rows``; every macro
wave steps open lines alone, so each such row is one its line stands at, passing it or closing there), the map selection
screens and the Proceed rows alike. The columns (`WP_LOG_FIELDS`; numpy, ordered by line then node): ``line`` (the line's
index in ``last_macro["lines"]``: its root env, world and option are that table's ``env``, ``root`` and ``action``),
``node`` (the row's ordinal among the MAP decisions the line stood at, 1 the first after the root's step: every record
counts, a Proceed row too, so it is no count of rooms), ``select`` (whether the row is a map selection screen: "The one
room close" above), ``room`` (**room k is the line's first standing at the k-th map selection screen it reaches by a
travel**, or, for the first, from a root that was no map selection screen: 1 is where the one room close closes the line,
2 the screen after the next room, ...; one record per line per k. 0 at a row that does not count: a Proceed row, the
root's own screen before the line's first map choice, and **a screen the line stands at again** because the policy took a
potion verb there, which is the same screen and keeps the number its first standing got: `_arm` disarms the line at a
screen until it travels), ``plies`` (the line's plies so far, the root
option included), ``ret`` and ``disc`` (the line's return from the root to that row, the step into the row included, and
the discount of a value there: exactly what the ceiling's waypoint fallback records, ``wp_ret`` and ``wp_disc``,
float32), ``w`` (the critic's W at the row: the wave's leaf value there, float32), ``fights`` (the fights the line has
played into, every one over at such a row), ``closed`` (whether the close rule closed the line at this row on its wave: a
``waypoint``, ``fork``, ``one_room`` or ``ahead`` close, or the cap's run ending there; a line the cap or the ceiling stops while it
stands at a row it passed keeps False), ``obs`` (the row's id among the rows handed to the sink; -1 without a sink) and
``floor`` (the row's ``scalars.floor``: the floors ahead close's test; appended 2026-11-11).
**The value at a record** is ``ret + disc * w``, in float32 with the product rounded before the sum (the search's own two
operations: what the ceiling's fallback computes, ``wp_ret + wp_disc * wp_v``, and what a close at that row computes).
**The ladder:** the value of a line had it closed after exactly k rooms, at its k-th map selection screen as it first
stood there (before any potion the policy drinks on that screen: what the one room close values at k 1), is that of its
one record with ``room == k``, read from the log alone. So one search under the full close (x3t-2's: the dynamic leaf with the waypoint
close) yields, on the same worlds, the **one room search's value** for each root, option and world (``room == 1``: the
same plies by the same policy up to that row, so equal up to the leaf passes' batch composition, bit for bit with a
row-wise agent), the value two rooms ahead (``room == 2``), ..., and each line's last record is its own close wherever it
closed at a MAP decision (``reason`` ``waypoint``, ``fork``, ``one_room``, or ``cap``). A line without a record of
``room == k`` did not stand at a k-th map selection screen: it ended first (a death, the run's or the act's end, the env's
caps, a cut, an error, the ceiling) or its own close came first (the full close's at an earlier screen, or at a Proceed
row: a line whose close condition is met in a room that ends on one, the boss's above all, closes at that Proceed row and
has no later record), and its value at rung k is its own line value (``q_k``). For a line that ended, that is what the
one room search gives it too; for one the full close closed earlier it is not (the one room line plays on to the screen).
**The lines' ends** (with the log on, two more columns of the line table, both engines): ``lines["outcome"]`` (the env's
outcome code where the line's close ended its episode, the schema's ``outcome`` enum: DEATH, VICTORY, ACT_END, the caps,
...; -1 where the episode went on) and ``lines["heart_killed"]`` (``ep_stats.heart_killed`` there). The close reason
``act_end`` covers a Heart kill, a keyless Act 3 end and an act episode's end, which the line table did not tell apart: a
re-valuation as P(win) of a line with no record at its rung reads these two (a win is ``heart_killed``). **The rows'
observations:** ``macro_wp_sink`` (a callable; None: no table leaves the search) is called once per macro wave that has
such rows, from `_expand` right after the pool wrote the wave (the next wave overwrites the block), as
``sink(tables, meta)``: ``tables`` a dict of numpy arrays ``[n, ...]``, fresh copies of those rows of ``macro_wp_tables``
(None: `Lookahead.names`, the agent's own tables, ``mask`` and, where the search has a reward rule (which reads it),
``monsters``; else any of the schema's observation or ring tables: the tables another W network reads), and
``meta`` with ``obs`` (the rows' ids ``[n]`` int64: the records' ``obs``), ``slot`` (their pool slots at that moment),
``row`` (their rows in the wave) and ``ply`` (0: a wave of root options; after it the lockstep walker's ply 1, 2, ..., and
1 for every in-place wave of the engine). The ids count the rows this `Lookahead` handed to its sink since it was built,
from ``macro_wp_obs_base`` (0 by default): **a search object's ids are its own**, so the shards of a ladder run over
several processes (or several `Lookahead`s in one) collide unless each takes its own base (shard i: ``i << 40``, say) or
its sink keys the rows by shard. The sink keeps what it wants (append, compress, write): the saved rows can be valued
again by another W network offline and joined to the records by ``obs``. Both engines write the same records (the lockstep
walker's wave by wave, their W taken when the wave's values reach the host; the engine's per cohort in `_merge` and
`_after_wave`; `_wp_log_note`), and the sink sees the same rows (in the engine's wave order, a cohort's rows among other
cohorts'). **What it costs:** the log alone, a mask over each macro wave's rows and a few small arrays per wave with a MAP
row (no pass, no pool call, no wait: W is the wave's own value); the sink, one gather copy of the MAP rows' tables per such
wave (4.9% of the lines' rows were MAP rows under the full close) plus whatever the sink does. Measured on xxxxxx's CPU
(2026-11-10, before the ``select`` and ``room`` columns: two more small arrays a wave): for a wave of 8,192 rows with 411
at a MAP decision, 9 us for the mask, 16 us for the records and 0.17 ms for the gather of the agent's eleven tables
(7,718 bytes a row, 3.2 MB; 0.24 ms and 10,070 bytes a row for every observation table), against the tens of milliseconds
of such a wave's pool call and leaf pass; a whole CPU search (a tiny network, K 4, the full close, 683k line rows, 33k
records) took 250.4 s with the log off, 250.4 s with it on and 252.0 s with a counting sink (+0.7%, inside that shared
box's noise). The rows themselves are the cost that matters: 7.7 kB each before the sink compresses them. The expert search
logs nothing (its settings turn the log off).

**The macro cutoff (delta)** (``macro_delta``; ``ppo.py --search-macro-delta``, ``eval.py --search-macro-delta``; 0.0, the
default, is the search of before bit for bit; the user's rule of 2026-11-04, notes/research.ideas.md 2026-11-04 "Does a macro
q gap's size predict how much of it realizes?" and its bullet "How much a hard cutoff filters"; notes/design.md "The macro
cutoff (delta) as built"): at a searched **macro** root (the out-of-combat kinds the macro search roots; the combat roots are
untouched), with ``q`` the root's ``q_bar`` per legal option as the score reads it and ``q_max`` their largest, the score
reads ``q~`` in its place: ``q~(a) = q_max`` where
``q_max - q(a) <= delta``, ``q(a)`` elsewhere (`_cut_q`). The target is ``softmax(l / T + beta_macro * q~)`` and the acting
score ``l / T_act + beta_macro * q~`` (`_act_rows`), one rule for both: the options within delta of the best keep their prior odds relative to each other (no gradient
between them, and the prior's argmax among them is the pick), the options further below are pushed down as before, so the
search overrides the network only where the network's pick is more than delta below the best option. delta is in q units
(one q unit is about 18.7 win points at floor 9; the user's value 0.1, which on control's roots took the roots without a
gradient from 36% to 84% and the acting overrides from 2.97% to 1.52%). At delta 0 the raw ``q`` tensor itself enters the
score (nothing recomputed; an option exactly at ``q_max`` is ``q_max`` already). **Left on raw q** (a measurement or a
recorded value, not the target or the decision): the adaptive expansion's margin rules (`_macro_fire`: where more worlds
are needed), ``q_legal`` and every recorded q table (the trace sets' ``q`` columns, the asynchronous records' ``q_m``:
offline analyses see the real gaps), the improved root value (`improved_value`: the acting distribution's value under the
raw q), the ``q_gain`` diagnostics, W's and V's targets, the A head's targets (`advantage_online.step` / `late_macro`:
the A targets come from the raw per-world ``q_k``, while the root policy pi' they are attached to is ``softmax(score)``, the
q~ target), and the edge tools' measurements (`v_edge`, `wp_edge`: their searches take a run's recorded delta as
`eval.search_kw_of` does, but the edge reads the lines' values, which the cutoff never touches). **Not raw, consistent with
the rule:** the regret term (`distill_train.regret_terms` takes ``u`` from the dump's recorded target ``tl``, the log of
the q~ target, so under a delta dump its gaps are in q~: zero inside the near set), as every reader of a trace's ``pi``.
Both engines apply it (lockstep in `_improve_call`, the asynchronous engine in `MacroAsync._finalize`:
tests/test_macro_async.py's ``semi_delta_nodes`` arm), and the expert search takes the base's setting. Diagnostics at the
macro roots, written at every delta: ``macro/moved_sum``, the roots whose target moved off the tempered prior
(TV(softmax(l / T + beta q~), softmax(l / T)) >= 1e-3: the q's doing, not the temperature's), and in lockstep
``macro/override_sum``, the roots whose acting argmax differs from the prior's (``l``'s argmax; the asynchronous engine acts
by the policy there: none); the ratios ``macro/moved_share`` and ``macro/override_share`` over ``macro/roots`` (`RATIOS`).
Unported in the bridge (`sts_bridge.search.unsearchable` refuses it by name; communication-mod-notes.md).

**The x0-free macro critic** (``w_at_x0``; ``ppo.py --macro-x0-node 0``; True, the default, is the search
above bit for bit; notes/design.md "The x0-free macro critic (2026-10-12)"): ``w_at_x0=False`` says the
macro critic W was trained at the macro decisions alone (`sts_train.chains`' module docs: a fight is one
transition of the macro chain), so it has no combat-row domain and nothing here may price W at a combat
row. With an out-of-combat kind searched, ``macro_leaf="combat_start"`` (W at the next fight's first
decision) and ``macro_rollout_rooms="elite_boss"`` (the hallway fights' lines close at their first
decision with W there) are refused: such a critic plays with ``fight_end`` over every fight, whose lines
price W at the first macro decision after the fight. A line the ceiling cuts **inside a fight**
(``scalars.turn`` > 0 where it stands) is valued by its rewards alone (``ret``: a loss, as a death is;
close reason ``ceiling`` kept) instead of W where it stands; a line the cap or the ceiling cuts out of
combat keeps W where it stands (a macro row). What does not change, checked: the combat lines' exits
(``c_w * W(y')`` and the exit term ``C + W(y') - W(y°)``: y' and y° are the first decision out of combat
after the fight, a macro row), a won fight into another fight's turn (V, ``close_on_win``), the roots'
``v_root`` (W at a macro root, V at a combat root), and the macro lines' closes at a fight's end, a
death, a run's VICTORY or the env's caps (a terminal under ``caps_lose``, the trainer's default). Left as
before (rare: none in the smokes under ``masked:implemented``): an engine error or an UNIMPLEMENTED cut
inside a fight takes its parent's value (W at a combat row), as does a cap's truncation under ``caps_lose``
off. ``w_at_x0=False`` needs ``chains="semi"``. ``eval.search_kw_of`` reads it from the checkpoint's
``macro_x0_node`` (True for an older checkpoint) and ``eval.search_kw_refusal`` reports the two settings
as eval's error.

**The macro waves' one pass** (``macro_one_pass``; ``ppo.py --search-macro-one-pass``, ``eval.py``'s flag of the same name;
False, the default, is the passes of before bit for bit; never the checkpoint's; item 4 of
docs/research/2026-10-24-leaf-pass-kernels-brief.md): under the W tower with the x0-free critic the macro waves run the routed
pass (``macro_stack`` None in `Lookahead.__init__`: two graph replays, the rows split by ``scalars.turn``, so the fights' plies
skip the tower and V stands at those rows), the tower pricing W out of combat alone. ``macro_one_pass`` makes them one
``stack="macro"`` replay with the tower on every row (`_expand`), measured cheaper than the split at every size (a B200: 36.4
against 40.6 ms at 8,192 rows, 4.9 against 6.7 at 512; the design doc's §2b, the brief's "As built"). The lines' values are the
same up to batch composition (one batch instead of two: the coarse keys' class of difference), except at the rare rows a macro
line reads inside a fight after an engine error, an UNIMPLEMENTED cut or a cap's truncation under ``caps_lose`` off ("The
x0-free macro critic": "Left as before"): the one pass gives W there, where the routed pass gave V; under the x0-free critic W
is untrained at a combat row, which is how every macro wave priced those rows before the tower (``macro_stack`` "macro"). None
in the smokes under ``masked:implemented``. **Under the second W** (``macro_w_net``: "The second W at the one room close") the
one pass is the tower-less stack (``macro_stack`` "combat": the trunk and the policy head, one replay): the lines read the
policy network's logits alone, every value of theirs being the second network's or an end's, so the tower would price rows
nobody reads (kept under ``macro_wp_log``, whose records hold the wave's W at a MAP row, and for a policy with a V tower,
which the combat stack would run instead). The same logits up to batch composition (one policy head). Measured 2026-11-11 on
the xxxxxx at 1,024 envs (notes/research.ideas.md "The round's wall time"): the routed pass (two replays) 823 ms a play step,
the one pass with the tower 740, without it 732: the gain is the one replay's, the tower's skip about 1% more; under the
leaf passes' kernel flags the routed pass 612, the tower-less one pass 538.

**The floor refund** (``floor_refund``; ``ppo.py --floor-refund``, the trainer's default since 2026-10-19; False, this
class's default, is the search above bit for bit; `rewards`' module docs "The floor refund"): the lines' reward rules pay
the floor credit back at a child whose episode ended without a bootstrap and without ``B`` (``term``: the env's
terminations, a death, a STALLED end, a cap's end under ``caps_lose``, a heart run's keyless Act-3 VICTORY, plus a cap's
cut under ``cap_terminal``): ``-p_floor * ep_stats.floor``, the run's absolute floor, **where the trainer's chains pay
it**: the macro lines' rule (``macro_rule`` under ``"semi"``) always, so a macro line that ends lost (a ``fight_end`` line's
death, an event's death, the env's caps and stall rule: "its rewards alone" above) sums the credits from its root and
the refund, ``-p_floor * floor(root)`` from its floors, what W's return from the root's floor is on a lost run; ``rule``
(every wave under ``"step"``, the combat waves under ``"semi"``) as V's chain, `rewards.combat_refund`: under ``"step"``
always, under ``"semi"`` only with the exit ``w`` (``c_w * W(y')``), never under ``const_diff``, whose combat chain was
never paid the floor credit (a combat line dying in a fight there pays its HP alone, V's survive-or-die gap staying C).
The one close that values a line as a loss before its end, the x0-free critic's ceiling inside a fight (a macro line:
the macro rule), adds ``macro_rule.lost_value(floor)`` (``-p_floor`` times the floor where the line stands) to its
rewards; the cap and the ceiling out of combat, the combat-start leaf and the fight's end take the critic as before (W
carries the refund in its level). A truncated child that bootstraps (a cap's cut without ``cap_terminal``,
UNIMPLEMENTED) and an errored one get nothing. ``eval.search_kw_of`` reads it from the checkpoint's ``floor_refund`` (0
for a checkpoint from before the flag).

**The annealed elite bonus** (``ppo.py --elite-bonus``; `rewards`' module docs; notes/design.md "The annealed elite bonus
(2026-10-19)"): the trainer sets the update's ``b`` (`set_elite_bonus`, the expert's search's too; 0, the default, is the
search above bit for bit: nothing is read), and a line's step that wins an elite fight of Acts 1-3 (the child's
``events.elite_won`` and ``scalars.act``: `rewards.elite_bonus_wins`) pays ``b`` **where the trainer's chains pay it**: in
the macro lines' waves under ``"semi"`` (their in-fight steps included: a ``fight_end`` line that wins the elite it plays out),
in every wave under ``"step"``, never in a combat wave under ``"semi"`` (V's chain). ``last["elite_bonus_rows"]`` counts the
call's paying line steps. Under the combat-start leaf (the trainer's default) a macro line closes at the next fight's first
decision, before any elite is won, so the bonus reaches the macro search only through W at the leaf (the macro critic learns
``b`` times the chance of winning the elite ahead), and the combat lines in an elite fight pay none: their chain is V's (their
exit ``C + W(y') - W(y°)`` prices two post-fight states, so the bonus cancels there but for W's prices of the reset items;
under ``"semi"`` with the exit ``w`` a ``b`` above 0 is refused, `rewards.elite_bonus_exit_refusal`). Never in the
evaluation's search (eval.py passes no ``b``) or the bridge's.

**The annealed hallway potion tax** (``ppo.py --hallway-potion-tax``; `rewards`' module docs; notes/design.md "The annealed
hallway potion tax (2026-10-19)"): the trainer sets the update's ``t`` and its tracker of the hallway fights
(`set_potion_tax(t, fights)`, `rewards.HallwayFights`, the expert's search's too; 0, the default, is the search above bit for
bit: nothing is read), and a line's step whose action is a potion verb (`rewards.potion_actions`: USE_POTION, DISCARD_POTION)
taken at a decision of a hallway fight pays ``-t`` in its reward, beside the turn cost and the combat charges, **where the
trainer's chains pay it**: every combat wave (V's chain under ``"semi"``), the macro lines' waves only under ``"step"`` (their
in-fight steps: a ``fight_end`` line's playout of a hallway fight); never a macro wave under ``"semi"`` (W's). Which parents
stand in a hallway fight follows the trainer's room rule wave to wave (`_expand`'s ``tax_parent`` and the waves' ``hall``):
at the roots the tracker's ``hall`` (the root's fight's segment began in a MonsterRoom: a root never knows that from its own
row once a Smoke Bomb has crossed into the next room's fight), then a child in a fight keeps its parent's flag where the
parent was in one, and takes its own room's where it entered the fight from out of combat. So the 1-turn combat search's
targets carry the tax: a root action or a line step that drinks or discards in a hallway costs ``t``, and lines that save
the potion score higher by it. ``last["potion_tax_rows"]`` counts the call's paying line steps (``expert/potion_tax_rows``
the expert's). Never in the evaluation's search (eval.py passes no ``t``) or the bridge's.

**The annealed key and boss bonuses** (``ppo.py --key-bonus``, ``--boss-bonus``; `rewards`' module docs; notes/design.md "The
annealed key and boss bonuses (2026-10-19)"): the trainer sets the update's triples (`set_key_bonus`, `set_boss_bonus`, the
expert's search's too; zeros, the default, are the search above bit for bit: nothing is read), and they are paid **where the
trainer's chains pay them**: in the macro lines' waves under ``"semi"`` (their in-fight steps included), in every wave under
``"step"``, never in a combat wave under ``"semi"`` (V's chain). **A key:** a child whose key scalar is 1 where its parent's was
0, the step not ending the episode (`rewards.key_gains`), pays that key's ``k``; the parents' key flags come with the wave
(`_expand`'s ``key_parent``: the roots' rows (`_key_root`), then each wave's children's ``keys`` (`_key_kw`)). So a macro line
that takes Recall at a campfire root or claims the emerald or sapphire key at a reward screen pays it at that step, under the
combat-start leaf too (the line acts out of combat until the next fight's first decision): the key bonus reaches the macro
search directly, and through W at the leaves (the keys still ahead). **A boss:** a child whose step won a boss fight of Acts
1-3 (``events.boss_won``; the act of the step's decision: the child's ``scalars.act`` less its ``events.act_delta``, since
the auto-steps after the Act-3 boss's kill can carry a run with the keys into Act 4) pays that act's ``b``; under the
combat-start leaf no macro line plays a fight and the boss fights' combat lines are V's chain, so the bonus reaches the search
through W at the leaf alone (as the elite bonus); a ``fight_end`` macro line that wins the boss it plays out pays ``b`` at
that step (A20's double boss: both kills, one line). ``last["key_bonus_rows"]`` and ``last["boss_bonus_rows"]`` count the
call's paying line steps (``expert/...`` the expert's). Never in the evaluation's search or the bridge's.

**The key forfeit** (the env's ``"sts": {"key_forfeit": true}``, schema 1.25, training only; ``ppo.py --forfeit-penalty``;
`rewards`' module docs "The key forfeit and its penalty"; notes/design.md "The key forfeit (2026-10-20)"): the pool's slots play
the env's config, so a line whose step makes the three keys unobtainable ends there, outcome FORFEIT: a terminal (``term``: no
leaf value), a loss (no ``B``; the floor refund at it where the line's rule pays one), closing a macro line as ``other``
(``last["macro/closed_forfeit"]`` counts them, logged only where the env forfeits). **The forfeit penalty** (``forfeit_penalty``:
``"hp"``, a number above 0, or None, the default: the search above bit for bit) is the rules' own (`rewards.ForfeitPenalty`, the
one the trainer applies), **where the trainer's chains pay it**: the macro lines' rule under ``"semi"`` (a MAP option that
strands the burning elite, a campfire choice past the last Recall, a chest's relic over its sapphire with no chest ahead: the
line's step pays ``-HP/80`` or ``-C`` at once, under the combat-start leaf too), every wave's rule under ``"step"``, never a
combat wave's under ``"semi"`` (V's chain; refused under ``"semi"`` with the exit ``w``, `rewards.milestone_exit_refusal`). The
x0-free ceiling's ``lost_value`` inside a fight is a death's price (the refund), not a forfeit's: unchanged. Never in the
evaluation's search (its config never forfeits and eval.py passes no penalty) or the bridge's.

**K by kind and the adaptive expansion at macro roots** (``macro_k_kinds``, ``macro_k_max`` M, ``macro_k_c`` c;
``ppo.py --search-macro-k-kinds``, ``--search-macro-k-max``, ``--search-macro-k-c``; None, 0 and 2.0 are the search above,
bit for bit; notes/design.md "K by kind and the adaptive expansion at macro roots (2026-10-13)"). **Why:** a macro line set
costs its leaf rows (2.5M a step at K 100 under the rollout leaf, about 1.7 us each on a busy GPU:
runs/analysis/2026-10-13-decoupled-search/RESULTS.md), and K is only worth its rows where the options' gap needs it (K =
(2 sd / gap)^2, the rollout leaf's per-world sd about 1.25: notes/research.ideas.md "Why the drafting head cannot move, in
numbers"): the deck-changing kinds need ~100 worlds, the map, event and reward-claim screens far fewer.

- *K by kind:* ``macro_k_kinds`` maps out-of-combat kind names (`MACRO_KINDS` but MATCH_GAME, refused: "The decision-kind
  mask"; ``"KIND:K,..."`` on the command line, `parse_macro_k_kinds`) to their K; a root of a listed kind gets that K, the others ``macro_k``. The seeds: the call's draw
  is the macro stream's ``(N, macro_k)`` of before whatever the kinds, and a root's world ``w`` is the draw's column ``w``
  below ``macro_k``, else world 0's seed plus ``w * WORLD_STRIDE`` mod 2^63 (`macro_world_seeds`, the combat roots' rule), so
  an env's first worlds are the ones it has without the kinds, the stream advances as before, and a root at K sees the first K
  worlds of any larger K. The line table is ragged (an option's lines contiguous, worlds ascending: line ``p * K + w`` at one
  K), ``q_bar`` is the mean over each option's own worlds (one reduction per world count), ``q_k`` is ``[R, W, 256]`` (R the roots, W the
  most worlds of a root, NaN past a root's own), and the world diagnostics read each root's own worlds. Every kind listed at
  ``macro_k`` is the search of before bit for bit; a kind listed at K gives its roots the lines and ``q_bar`` of a run at K
  everywhere (the same ``macro_k``, so the same draw), bit for bit where a leaf pass's values do not depend on its other
  rows (on the CPU a pass's batch composition moves them by float32 rounding: the lines agree, the values to ~1e-8).
- *The adaptive expansion:* once a root's first line set (its K worlds) has closed, the combat roots' rule
  (`combat_k_fire` under ``expand_rule`` and ``expand_se``, the combat roots' settings: two options with the same value in
  every world are one, ``a2`` the best distinct from ``a1``; by default the two best by ``q_bar`` and the standard error
  ``sqrt((s1^2 + s2^2) / K)`` of independent worlds, the rule of before; "The expansion's contenders and standard error"
  above for the others, the "score" key ``q_bar + (l / T) / macro_beta``) runs on its
  options' per-world values, per K, for every root below M; a root whose two contenders lie within c standard
  errors gets worlds K to M - 1 (seeds by the rule above, so its M worlds are the first M of a run at K M), its options' lines
  built on them (the same options) and followed by the same rules as a second
  macro line set inside the same call, interleaved with the combat lines as the first (the call's latency grows; the rows are
  the point); ``q_bar`` is then the mean over all M worlds. c 0 never expands (the rule is a strict inequality); a root at K
  >= M never does either. Diagnostics: ``macro/expanded_roots``, ``macro/expanded_share`` (over the roots),
  ``macro/expand_would_fire/<rule>`` (the roots below M each rule would expand: above),
  ``macro/expanded_lines`` and ``macro/expanded_plies`` (the second set's lines and rows), ``macro/rows_saved`` (against every
  root below M at M: an unexpanded root below M would have taken (M - K) / K times its first set's rows more; a root
  at K >= M, unlisted under the intended K = M, counts nothing) and per kind
  ``kind/<K>/expanded_roots`` and ``expanded_share``. ``last_macro`` carries per root ``worlds`` and ``expanded``.
- Both are unported in the bridge (`sts_bridge.search.unsearchable` refuses them).

**The improved root value** (``last_root_value``; ``ppo.py --w-search-mix``, ``--v-search-mix``; notes/design.md "The
search's root value as a critic target (2026-10-13)"): after every `improve` call, ``last_root_value`` is a float32 tensor
``[N]`` on the device: at a searched root the value of the improved policy, ``sum_a pi'(a) q(a)`` over the root's options
**with a searched q**, with ``pi' = softmax(score)`` renormalised over them (`improved_value`; under ``macro_act_temp`` the
acting score ``last_act_score``: the value of the policy that acts, which W's TD targets measure too, notes/design.md "The
decoupled acting temperature (2026-10-20)"; the target score otherwise, the same tensor) and ``q`` the per-option values
the score was built from (a combat root's ``qfull``: the mean over its worlds, after the second ply and the free-kill root
term; a macro root's ``q_bar``, the mean over its worlds). An option has no searched q when every one of its lines
errored on the root option's own step (each such line's q is the root's own value; every legal option is expanded, so
nothing else lacks one): the value leaves it out instead of completing it with ``v_root``. **Why the value differs from the
policy target there:** the scores (the policy's target) take such options at ``v_root`` (the fallback, Gumbel MuZero's
completed Q-values), which is harmless for a policy target, but as a value target it would pull the critic toward its own
old value ``W_old``, anchoring W where the search is meant to move it; renormalising over the searched options makes it the
improved value of the options the search looked at. A root none of whose options errored gets the full softmax (both
conventions agree). NaN at every other row:
outside the decision-kind mask, a ``skip`` row, no legal action, a root the determinizer refused (combat or macro; flagged
in ``last_unsearched`` or not), or a root none of whose options has a searched q. It is the MuZero/Gumbel value target: the
search's estimate of the improved policy's value at the root, which the trainer otherwise discards. It is read from the
call's final ``score``, ``qfull`` and ``legal`` after the scores are formed (one more softmax and reduction per call, at
every setting, and host bookkeeping of the errored options; nothing it computes feeds the scores, the diagnostics or a random
stream, so the search is the one of before, bit for bit). Its scale is the critic the lines price their leaves with: V's at
a combat root (the combat reward and the leaf's V, ``c_w * W`` or the exit term at a fight's end), W's at a macro root under
``chains="semi"`` (the macro reward and the macro stack's W).

**Expert iteration on a slice of roots** (``expert``; ``ppo.py --expert-frac f`` with ``--expert-combat-k``,
``--expert-horizon-turns``, ``--expert-max-plies``, ``--expert-macro-k``, ``--expert-macro-fights``, ``--expert-macro-ceiling``,
``--expert-macro-rollout-rooms``; None or f 0, the default, is the search above bit for bit; notes/design.md "Expert iteration on a slice of roots
(2026-10-13)"). **Why** (notes/research.ideas.md "the drafting fixed points and their fixes", item 4): a deeper search (K 12
worlds over two turns at combat roots: +5.4 at play time; K 100 worlds over two fights at macro roots) costs too much to be
every root's target, but at a tenth of the roots it costs a tenth, and its target lies above the regular search's own
ceiling: the rows it marks train toward a policy the regular search could not have produced. **What:** ``expert`` is a dict
(`EXPERT_OVERRIDES` and ``frac``) and the expert (`Expert`) is a **second `Lookahead`** built from this one's settings with
the dict's overrides (its own K at combat roots, its own horizon of turns and ply bound, its own K at macro roots, its
fights and ceiling, and its macro lines' rooms (``macro_rollout_rooms``: ``to_elite_boss``, "The dynamic leaf", say; the
base's when not overridden, as its leaf always is); the same env, agent, tables, device, reward rule, decision-kind mask, beta, prior temperature,
acting temperature, dedup,
chunk, groups, profile and the same `ExitSnapshots` object (the driver's or this one's), so its combat lines' exits
read the same pre-fight snapshots), with **its own streams**: its determinization, macro and Gumbel streams are seeded from
``det_seed`` and a fixed salt (`EXPERT_SALT`), so the regular search's streams draw what they always drew, and the roots'
draw below has a stream of its own. The expert's K is one per class (``macro_k_kinds`` None, ``macro_k_max`` and
``combat_k_max`` 0: no K by kind, no adaptive expansion: the expert's settings name one K, and the base's expansion
ceiling M may lie below it). Its reward state is the regular search's (`reset` and `advance` alias ``h0`` and ``paid``
onto it: the one driver protocol, no second call site). **In `improve`**, after the regular `_improve_call` produced
``score``: the expert's eligible roots are the roots the regular search **searched** this call: the combat roots it
expanded (`last_combat_roots`: in the mask, a legal action, not skipped, not refused) and the out-of-combat roots it
determinized (`last_macro["envs"]`), **never a MATCH_GAME root** (the user: Match and Keep is luck; since 2026-10-20 no
mask holds one, "The decision-kind mask", and this filter stays as a second guard); each env draws one
uniform from the roots' stream per call (whatever the roots, so a call's draw never depends on the calls before it) and
an eligible root is chosen when its uniform is below ``frac`` (per-root Bernoulli: a binomial count, f 1 every eligible
root); a `skip` mask leaves the chosen roots alone and the expert's `_improve_call` runs on them (the same ``ml`` and
``v_root``; a call with no chosen root runs nothing, so the expert's streams advance only when it searches), and **the
expert's rows replace the chosen rows of ``score``** (`last_expert_rows`): a chosen root the expert's determinizer refused
keeps the regular score, as does every other row; the target, the action and ``searched`` read the replaced score as they
read the regular one (an expert row is a searched row; under ``macro_act_temp`` the expert's acting rows replace the regular
ones in ``last_act_score`` likewise, and its root values are its acting distribution's). **Diagnostics** ``expert/``: ``combat_roots`` and ``macro_roots``
(the rows replaced, per call), ``chosen`` (the roots drawn) and ``refused`` (drawn but not searched by the expert),
``agreement_combat`` and ``agreement_macro`` (the share of the expert's roots where its argmax is the regular score's),
``q_gain_combat`` and ``q_gain_macro`` (the mean over its roots of ``sum_a (pi_expert(a) - pi_regular(a)) q_expert(a)``,
``pi`` the softmax of each score: how much the expert thinks its target improves on the regular one, in its own ``q``;
ratios of sums, `RATIOS`: ``last`` carries the sums, ``agree_*_sum`` and ``q_gain_*_sum``, and the consumer's `finish_stats`
over a rollout's calls writes the ratios, as for the combat search's own), ``s`` (the expert's seconds per call: its search
and this bookkeeping), ``pool_slots`` and ``pool_slots_max`` (its call's peak; the pool's own ``pool_slots`` and
``pool_capacity_max`` are written after the expert ran) and the expert's own counters prefixed (``expert/children``,
``expert/plies``, ``expert/combat_k/*``,
``expert/macro/*``, ``expert/kind/<K>/*``, ``expert/lines/*``, ...; `finish_stats` reads the prefix past ``expert/`` for
`RATIO_SCOPES`), but its per-row means over all N rows (``q_gain``, ``agreement``, ``target_entropy``: meaningless on a
slice). The regular search's own diagnostics describe the regular search (its ``q_gain`` and ``agreement`` are computed
before the replacement). Refused: ``frac`` outside (0, 1]; an override that is not a `Lookahead` setting; and whatever
`Lookahead` refuses of the expert's settings (its checks run on them: ``horizon_turns`` 2 needs the turn horizon,
``macro_fights`` 2 needs ``macro_leaf="fight_end"``). An evaluation plays one search (`search_policy` builds none) and the
bridge never sees the expert: it is a training-time target device.

**The asynchronous macro search** (``macro_async``, ``macro_async_rows`` R, ``macro_async_max_lines`` L; ``ppo.py
--search-macro-async``, ``--search-macro-async-rows``, ``--search-macro-async-max-lines``; False, the default, is the search above
bit for bit; the design docs/research/2026-10-24-async-macro-search-design.md, the build brief
docs/research/2026-10-24-async-macro-build-brief.md; notes/design.md "The asynchronous macro search (2026-10-24)"). **Why:**
the rollout step is in lockstep, so it cannot end before the longest out-of-combat line of its ~10k closes: the longest
hits the 400-ply ceiling at every step and the tail plies carry a few hundred rows each at a fixed cost per pass; 4.5-6.6
of a 7.5-second step on the xxxxxx was the macro set running alone (the design's §1). The macro search is worth nothing at
play time on the current lineage and the loss at a searched row is the cross-entropy toward the target, which does not
depend on the action taken, so the search can be freed from the step. **What:** at an out-of-combat root the env **acts by
the policy** (`improve` returns ``ml`` at the macro rows, enqueued or refused, as it returns an unsearched row's; under
``macro_act_temp`` T_act, set and not 1, the enqueued rows of ``last_act_score`` are ``ml / T_act`` on their legal options,
T_act equal to T included, where lockstep acts by the target itself: here there is no target to act by), and the root
is **enqueued** (`MacroAsync.enqueue`): the same seeds from the same stream (the macro stream's ``[N, macro_k]`` draw per
call), `_macro_setup` (K per kind; under ``macro_k_max`` M **every** world a root may
need, K to M - 1 idle until the rule fires, since the env moves on; the refused envs in ``last_unsearched`` as before), the
roots' reward state and parent fields captured at that step, their logits and values left on their way to the host (the
call's copies behind their events, read when the cohort settles: the expansion's prior and the second set's fallback; a
wait here would queue the enqueue behind the wave in flight from the call before), and wave 1 launched, the first sets'
root slots released as it returns (`pool_expand` made their clones; the extra worlds' slots stay until the first sets
close). The call's roots form
a **cohort**; the lines of every open cohort run together in the engine's **waves** (`MacroAsync.gen`, a generator in the
call's `_interleave` after the combat sets, whose lines stay in lockstep): each turn resolves the previous wave (the one
wait), applies `_to_combat_start_gen`'s bookkeeping to its rows in float32 numpy (the ply accounting, the cap and the
ceiling with the x0-free rule and the floor refund's ``lost_value``, the close reasons through `_close_reasons`, a closed
line's value as `_close_lines`' combat-start branch forms it), closes lines (their slots released, `VecEnv.pool_release`),
merges the fresh wave 1s' open rows into the **open set** (a struct of arrays over the open lines in line order), and
launches the next wave over every open line (`_expand` in place: the chunking, ``pool_ahead`` and dedup apply unchanged;
the profile's ``wave/macro/<ply>`` reads "per engine wave", the ply reported as 1 since a wave mixes plies) while the
budget rule says so: **another wave while the open set holds at least R lines, or more than L lines are held** (open or
closed, awaiting their cohort); at least one wave a call while any line is open. The rule is tested **before** a turn's
resolve (the open set and the held lines only shrink across one, so this launches at most one wave more than a check after
it would), so the wave a call launches last stays in flight: the call ends without waiting for it, and the next call's
first turn (or the flush's) resolves it. Its pass overlaps the host work that follows up to the step's first synchronization
of the stream, which today is the trainer's copy of the sampled actions to the host right after the call (``ppo.py``'s one
sync per step), so the step still waits for that pass there: a side stream for the engine's passes, or the actions copied
ahead of the launch, is the lever left. A cohort whose lines all closed is **settled**:
after its first sets the expansion's rule (`_macro_fire`, the same `combat_k_fire`) and the second set as one more wave 1
(the extra worlds' slots released once it cloned them, or unused); after its second set, or without one, it is **finalized** by
`_macro_finish` (`_macro_gen`'s own second half over the cohort's lines together: ``q_bar``, the
``q_k`` table, ``valued``, the ``kind/*`` and ``macro/*`` diagnostics, ``macro/roots`` among them, so a call's
``macro/agreement``, ``macro/q_gain`` and ``macro/expanded_share`` are ratios over the roots finalized in it; the enqueue
reports ``macro/undeterminized`` and the ``kind/*/options`` counts in its own call, ``async/enqueued_roots``
its roots), its score (``l / T + beta_macro
* q_bar`` on the legal options) and improved root value (`improved_value` over ``valued``, the target score's: the acting
distribution is the policy's) formed, and one `AsyncRoot` per root appended for `drain_async` (its ``score`` on the device,
``v_improved``, ``q_k``, ``expand``, ``worlds``, ``expanded``, ``lines`` and its cohort's `AsyncBatch`: the trainer writes
``targets[t, env]`` and ``vsearch[t, env]`` from them after every call, `ppo.write_async_targets`). A cohort is finalized in
the engine's turn right after its own wave's resolve, where `_macro_finish`'s host reads wait for the combat set's wave in
flight at most (after the interleave they would wait for the wave left in flight). `flush_async` runs the
open lines to their ends (the window's end: one tail per update), finalizes every root, reports its waves' ``elite_bonus_rows``,
``potion_tax_rows``, ``key_bonus_rows``, ``boss_bonus_rows`` and ``macro/closed_forfeit`` beside ``async/flush_s`` (its
seconds; ``ppo.py`` accumulates the flush's dict as a call's, so per update every time in it, this one included, is divided
by the window's steps; ``lines/macro_tail_s`` keeps its meaning, the engine's turns after the combat sets ended) and clears
the pool; `async_open`
is ``(held lines, open lines)``. **Bit for bit:** with R 0 every call runs its lines to their ends ("finish everything each
call"): the waves are then `_macro_gen`'s rows in its order, chunk boundaries and line order included, and a cohort's
finalize is lockstep's call on the same arrays, so every record's ``score``, ``v_improved``, ``q_k`` and the diagnostics
equal lockstep's targets bit for bit on the CPU (tests/test_macro_async.py pins it, across the step chain's defaults and
the two chains with the rollout leaf, the dynamic leaf, K by kind, the expansion, the x0-free critic, the floor refund,
the milestone bonuses, chunked waves and the pool ahead); under the real rule the same lines and values up to float
reassociation (other batch compositions; the dedup groups included). **Refused:** the expert slice (its macro roots run in
lockstep and read ``last_macro``, None under the flag), ``depth`` 2 (untested with the engine), a ``kinds`` without an
out-of-combat kind; ``ppo.py`` also refuses the CCR mode; ``eval.py`` refuses the flag (at
play time the target is the action) and ``eval.search_kw_of`` never passes it on. The rollout trace and ``--a-train 1`` take
the finalized roots' rows late, from the same records (track T3: `rollout_trace.RolloutTrace.late_macro`,
`advantage_online.OnlineTargets.late_macro`; ``ppo.py``'s module docs "The asynchronous macro search"). **Diagnostics** ``async/``: ``open_lines`` (after the call), ``held_lines``,
``open_rows`` and ``waves`` (the call's in-place waves and their rows), ``enqueued_roots``, ``finalized_roots``,
``age_steps`` (`RATIOS`: a finalized root's calls from enqueue to finalize, mean) and ``age_steps_max``, ``pool_live``,
``cohorts``, ``host_s`` (the engine's own bookkeeping), ``enqueue_s`` and, from the flush, ``flush_s``; ``macro/q_gain`` and ``macro/agreement`` (`RATIOS`)
are the finalized roots' gain and argmax agreement against the policy (``q_gain``, ``agreement`` and ``target_entropy``,
the row means, describe the combat rows alone under the flag); ``pool_slots`` is the live slots at the combat sets'
release (the pool's ``pool_len`` counts released ids too). The combat sets' slots (the roots, the wave-1 children, the
expansion's) are released at each call's end in place of the pool's clear, which runs only in the flush.

The hidden state is never read: each root is determinized from a seed of this module's own
streams, so the children see a plausible draw order and fresh RNG streams, never the true ones
(``pool_roots(envs, None)``, the true hidden state, is the pool's tests-only path: nothing here
passes ``None``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import logging
from concurrent.futures import wait as futures_wait

import numpy as np
import torch
from sts_env import layout

from .chains import CHAINS
from .combat_charges import CombatCharges
from .combat_charges import check_env as check_charges_env
from .combat_charges import check_settings as check_charges
from .combat_exit import DEFAULT_CONST, DEFAULT_RESET, ExitSnapshots
from .combat_exit import check_settings as check_exit
from .models import NEG, masked_logits
from .rewards import (FREE_KILL_COLUMNS, POTION_TAX_ROOM, combat_refund, elite_bonus_exit_refusal, elite_bonus_wins, turns_passed, free_kill_misses, free_kill_on, make_rule,
                      KEY_COLUMNS, boss_bonus_wins, key_gains, milestone_exit_refusal, parse_forfeit_penalty, key_forfeit_on,
                      potion_actions, map_select,
                      plays_final_act, weights_array, auto_claims_potions, afterstate_nodes, discard_only_for_waiting_potion,
                      hp_scale_of)

# The fewest combat children a call splits into interleaved line sets (`Lookahead.groups`).
GROUP_MIN = 2048

# The fewest rows a deduplicated wave hashes (``dedup``): below, a pass costs about the same
# whatever its rows (graph buckets), and the hash's kernels, which the host waits for, would not pay.
DEDUP_MIN_ROWS = 256

# The initial capacity of the children block, per root: the legal count's mean is 6, its
# observed maximum 32 (a hand of 10 against 5 monsters has 51 legal inputs). The block grows
# when a step needs more.
CHILDREN_PER_ROOT = 16

TORCH_DTYPE = {np.dtype("int32"): torch.int32, np.dtype("int16"): torch.int16, np.dtype("uint8"): torch.uint8}

# The four in-combat decision kinds (the turn or ply horizon) and the eleven out-of-combat ones
# (the combat-start horizon; module docs), by the schema enum's names.
COMBAT_KINDS = ("COMBAT_TURN", "HAND_SELECT", "GRID_SELECT", "CARD_CHOICE")
MACRO_KINDS = (
    "NEOW", "MAP", "EVENT", "MATCH_GAME", "COMBAT_REWARD", "CARD_REWARD", "BOSS_RELIC", "SHOP", "CAMPFIRE",
    "DECK_SELECT", "CHEST",
)

# `--search-kinds` aliases: the decision kinds searched (the names of the schema's enum; ``all``: every kind but
# `NEVER_SEARCHED`'s).
KIND_ALIASES = {
    "combat": COMBAT_KINDS,
    "all": None,
}
# The decision kinds no search ever roots (module docs "The decision-kind mask"; the user, 2026-10-20): no kind list
# names one (`kind_names`), no `Lookahead` mask holds one, no K by kind lists one (`parse_macro_k_kinds`). They stay
# out-of-combat kinds (`MACRO_KINDS`: the macro chain's rows, the exit snapshots), and a line passing through one plays
# it by the policy. `sts_bridge.search` mirrors both (its tests read them from this source).
NEVER_SEARCHED = ("MATCH_GAME",)
NEVER_SEARCHED_WHY = (
    "Match and Keep (MATCH_GAME) is never searched (the user, 2026-10-20: the event is too specialized for this search; "
    "a return to it needs a module of its own; sts_train.search's module docs \"The decision-kind mask\")"
)

# Why a macro line closed (`Lookahead._to_combat_start`; ``macro/closed/<name>``). ``fight_end`` and
# ``ceiling`` (appended: the codes before them keep theirs) close lines under ``macro_leaf="fight_end"``
# and the ply ceiling (module docs "The rollout leaf, the ply accounting and the prior temperature"); ``waypoint``
# (appended too) closes a line at the first MAP decision after its fight-end close condition under ``macro_waypoint``
# (module docs "The waypoint close"); ``fork`` (appended too) closes a line at a MAP decision that is a fork after its N-th
# fight, or a new act's first, under ``macro_fork`` (module docs "The fork close"); ``one_room`` (appended too) closes a line
# at the first map selection screen it stands at once it has left its root's own, under ``macro_one_room`` (module docs "The
# one room close"); ``ahead`` (appended too) closes a line at the first map selection screen whose floor is at least its
# root's floor + M, under ``macro_ahead`` (module docs "The floors ahead close").
OPEN = -1
CLOSE_REASONS = ("combat_start", "act_end", "death", "cap", "unimplemented", "error", "env_cap", "other", "fight_end", "ceiling",
                 "waypoint", "fork", "one_room", "ahead")
# How a combat line closed, for `Lookahead.line_diag`'s record (`Lookahead.last_line_close`): still open at the ply bound
# (the critic at its last leaf), the turn boundary (the critic at the leaf), a terminal end (its rewards alone), a truncation
# (the env's cap: bootstrapped, or an end under ``cap_terminal``), left combat alive (a turn-0 leaf: the exit term or ``c_w *
# W``; ``close_on_win`` too), an engine error (the parent's value).
LINE_OPEN, LINE_BOUNDARY, LINE_TERMINAL, LINE_TRUNCATED, LINE_LEFT, LINE_ERROR = range(6)
LINE_CLOSE = ("open", "boundary", "terminal", "truncated", "left", "error")
# A macro wave at the old leaf stays whole up to this many rows (the defaults' batches: K 4 at 1,024 envs is
# under 5k); above it, and under ``fight_end`` always, it goes in chunks of the compiled runner's `chunk` or of
# `MACRO_CHUNK_ROWS` when the agent is not compiled (eval): a wave at K 100 holds ~10^5 rows, ~10^7 tokens in one pass.
MACRO_WHOLE_MAX = 16_384
MACRO_CHUNK_ROWS = 8_192
# The second W at the one room close (``macro_w_net``; module docs of that name): a wave's closing rows go through the W
# network in passes of at most this many rows.
W_NET_ROWS = 8_192
# Its passes (``macro_w_net_pass``; module docs): one per wave, or one per call over the call's distinct closing rows, which
# are found among at most `W_NET_CALL_ROWS` rows at a time (the rows' tables sit on the device together).
W_NET_PASSES = ("wave", "call")
W_NET_CALL_ROWS = 65_536
# The win-probability mode of the combat search (``combat_v_net``; module docs of that name). The plies a line still open
# at its ply bound plays past it (END TURN where legal, else the policy's action) before it is left without a value; the
# rerolls of a line that wins its fight inside the horizon when ``combat_rerolls`` is not given; how a line was valued
# (`Lookahead.line_diag`'s ``how``: not at all, by V at a turn boundary, by the end rule, by its rerolls); the salt of the
# rerolls' seeds (`reroll_seeds`).
COMBAT_V_EXTRA_PLIES = 8
COMBAT_REROLLS = 4
PW_NONE, PW_V, PW_END, PW_REROLL = range(4)
PW_HOW = ("none", "v", "end", "reroll")
PW_UNITS = ("is a term in the reward's units: refused under combat_v_net (the win-probability mode of the combat search, whose "
            "lines' values are win probabilities and nothing else)")
REROLL_SALT = 0x5EED_4E40_11A5
# One world for world-independent lines (``macro_one_world``; module docs of that name): the decision kinds whose roots run
# **all K worlds of every option at once**, in the first line set. A scheduling choice only: **correctness never depends on
# it** (an option of a listed kind simply runs its K worlds, as the K-world search does; the others run world 0 first, and
# their worlds 1..K-1 start inside the same walk at the ply where world 0's line reads its world: `Lookahead._ow_early`,
# `_ow_joiner`). Listed: the kinds whose options the rule almost never frees and whose lines are long, so that starting
# their other worlds late would lengthen the walk by more waves than the rows save
# (docs/research/2026-11-11-one-world-phase-a.md §6.2: no MAP or BOSS_RELIC option is ever world-independent, a MAP root's
# lines being the long ones; EVENT, NEOW and CHEST roots hold 0.8% of the rows the rule saves, and an event's option can
# start a fight).
ONE_WORLD_ALL_KINDS = ("MAP", "BOSS_RELIC", "EVENT", "NEOW", "CHEST")
(COMBAT_START, ACT_END, DEATH, CAP, UNIMPLEMENTED, ERROR, ENV_CAP, OTHER, FIGHT_END, CEILING, WAYPOINT, FORK,
 ONE_ROOM, AHEAD) = range(len(CLOSE_REASONS))
# The floors ahead close (``macro_ahead``; module docs "The floors ahead close"): the ply ceiling eval.py's and critic_rows'
# searches take at least under the switch when none is given (`eval.search_kw_of`: the run's own where it is higher): a +1
# line plays a whole floor, an act's boss, its rewards and its relic included (measured: notes/design.md "The floors ahead
# close as built"). `Lookahead` itself keeps the ceiling it is handed: a script building one passes this.
AHEAD_CEILING = 1000
# The waypoint log's columns (``macro_wp_log``; module docs "The waypoint log"): per record the line (its index in
# ``last_macro["lines"]``), the row's ordinal among the MAP decisions that line stood at (1: the first after the root's step,
# a done room's Proceed row counted), the row's ordinal among the **map selection screens** the line stood at after it left
# its root's own (1: where the one room close closes; 0: a row that is none), whether the row is a map selection screen, the
# line's plies so far (the root option included), its return from the root to the row and the discount of a value there
# (what the ceiling's waypoint fallback records), the critic's W at the row, the fights the line has played into, whether
# the line closed at the row by its close rule, the row's id among the rows handed to ``macro_wp_sink`` (-1 without one),
# and the row's floor (``scalars.floor``: the floors ahead close's test; appended 2026-11-11).
WP_LOG_FIELDS = (("line", np.int64), ("node", np.int64), ("room", np.int64), ("select", np.bool_), ("plies", np.int64),
                 ("ret", np.float32), ("disc", np.float32), ("w", np.float32), ("fights", np.int64), ("closed", np.bool_),
                 ("obs", np.int64), ("floor", np.int64))

# The combat search by room (``combat_hard``; module docs "The combat search by room"): a combat root is **hard** when its
# fight's room (``scalars.room_kind``, the schema's ``room_symbol`` vocabulary: the burning elite's is ELITE, EMERALD being
# the map's symbol alone) is one of `HARD_ROOMS`, or its act is `HARD_ACT` (every fight of Act 4, the Heart's act); an
# event's fight (room EVENT) is hard in Act 4 alone. The spec's keys: K worlds, the horizon's turns and the ply bound.
HARD_ROOMS = ("ELITE", "BOSS")
HARD_ACT = 4
COMBAT_HARD_KEYS = ("k", "turns", "plies")
# The spec's optional keys: the hard class's own variance-adaptive expansion (module docs "The variance-adaptive expansion"):
# ``k_max`` M (0, the default: none) and ``c`` (the threshold in standard errors; absent: the search's ``combat_k_c``).
COMBAT_HARD_OPTIONAL = ("k_max", "c")


def parse_combat_hard(spec) -> dict | None:
    """``combat_hard`` (module docs "The combat search by room") from its spec: None, ``""`` or ``none`` is off (None); a
    string ``k=K,turns=N,plies=P[,k_max=M][,c=C]`` (every key of `COMBAT_HARD_KEYS` once, each an integer >= 1; the optional
    `COMBAT_HARD_OPTIONAL`: ``k_max`` an integer >= 0, 0 none, else above K with K >= 2; ``c`` a positive number) or a dict
    with the same keys gives ``{"k": K, "turns": N, "plies": P, "k_max": M, "c": C}`` (``k_max`` 0 and ``c`` None when
    absent: `Lookahead` fills ``c`` with its ``combat_k_c``). ValueError on anything else."""
    if spec is None:
        return None
    if isinstance(spec, str):
        s = spec.strip()
        if s.lower() in ("", "none"):
            return None
        items = {}
        for part in s.split(","):
            if "=" not in part:
                raise ValueError(f"combat_hard {spec!r}: expected key=value parts ({', '.join(COMBAT_HARD_KEYS + COMBAT_HARD_OPTIONAL)}), "
                                 f"not {part!r}")
            key, val = (x.strip() for x in part.split("=", 1))
            if key in items:
                raise ValueError(f"combat_hard {spec!r}: {key!r} given twice")
            items[key] = val
    elif isinstance(spec, dict):
        items = {k: v for k, v in spec.items() if not (k in COMBAT_HARD_OPTIONAL and v is None)}
    else:
        raise ValueError(f"combat_hard must be None, a spec string or a dict, not {type(spec).__name__}")
    unknown = sorted(set(items) - set(COMBAT_HARD_KEYS) - set(COMBAT_HARD_OPTIONAL))
    missing = [k for k in COMBAT_HARD_KEYS if k not in items]
    if unknown or missing:
        raise ValueError(f"combat_hard {spec!r}: the keys are {', '.join(COMBAT_HARD_KEYS)} (and {', '.join(COMBAT_HARD_OPTIONAL)}) "
                         f"(unknown {unknown}, missing {missing})")

    def integer(key, v, low):
        ok = (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, str) and v.strip().isdigit())
        if not ok or int(v) < low:
            raise ValueError(f"combat_hard {spec!r}: {key} must be an integer >= {low}, not {v!r}")
        return int(v)

    out = {key: integer(key, items[key], 1) for key in COMBAT_HARD_KEYS}
    out["k_max"] = integer("k_max", items["k_max"], 0) if "k_max" in items else 0
    if out["k_max"] and out["k_max"] <= out["k"]:
        raise ValueError(f"combat_hard {spec!r}: k_max (the adaptive expansion's worlds) must be 0 (off) or above k {out['k']}, not {out['k_max']}")
    if out["k_max"] and out["k"] < 2:
        raise ValueError(f"combat_hard {spec!r}: k_max {out['k_max']} (the adaptive expansion) needs k >= 2 (the across-world deviation), not {out['k']}")
    c = None
    if "c" in items:
        v = items["c"]
        try:
            c = float(v) if not isinstance(v, bool) else float("nan")
        except (TypeError, ValueError):
            c = float("nan")
        if not (math.isfinite(c) and c > 0):
            raise ValueError(f"combat_hard {spec!r}: c (the expansion's standard errors) must be positive, not {v!r}")
    out["c"] = c
    return out


def format_combat_hard(hard: dict | None) -> str | None:
    """`parse_combat_hard`'s dict back as its spec string (None stays None; ``k_max`` and ``c`` written when set)."""
    if hard is None:
        return None
    s = ",".join(f"{k}={hard[k]}" for k in COMBAT_HARD_KEYS)
    if hard.get("k_max"):
        s += f",k_max={hard['k_max']}"
    if hard.get("c") is not None:
        s += f",c={hard['c']:g}"
    return s

# The macro lines' leaf (``macro_leaf``) and the fights a ``fight_end`` line plays out
# (``macro_rollout_rooms``: every fight, or those in an ELITE or a BOSS room; ``to_elite_boss`` plays every fight too);
# module docs.
MACRO_LEAVES = ("combat_start", "fight_end")
ROLLOUT_ROOMS = {"all": None, "elite_boss": ("ELITE", "BOSS"), "to_elite_boss": None}
# The rooms whose fight's end closes a ``fight_end`` line before its N-th fight (``to_elite_boss``, the dynamic leaf; module
# docs "The dynamic leaf"); under the other values a line closes after its N-th fight alone.
CLOSE_ROOMS = {"to_elite_boss": ("ELITE", "BOSS")}

# The diagnostics that are means: ``<prefix>/<name>`` is ``<prefix>/<numerator>`` over
# ``<prefix>/<denominator>`` (`finish_stats`), so they average correctly over many calls.
RATIOS = {
    "line_len": ("plies", "lines"),
    "q_gain": ("q_gain_sum", "roots"),
    "world_sensitivity": ("world_differs", "world_roots"),
    "q_sd": ("q_sd_sum", "q_sd_n"),
    "time_share": ("s", "total_s"),
    # ``take/``: the free kills the lines take (module docs)
    "mass_target": ("mass_target_sum", "roots"),
    "mass_policy": ("mass_policy_sum", "roots"),
    "blind_rate": ("audit_blind", "audit_kills"),
    # ``combat_k/``: K worlds at combat roots (module docs)
    "expanded": ("expanded_roots", "roots"),
    "q_std": ("q_std_sum", "q_std_n"),
    "q_std_best": ("q_std_best_sum", "roots"),
    "gap_best2": ("gap_sum", "gap_roots"),
    # ``macro/`` and ``kind/<K>/``: the adaptive expansion at macro roots (module docs "K by kind and the adaptive
    # expansion at macro roots")
    "expanded_share": ("expanded_roots", "roots"),
    # ``expert/``: the expert's agreement with the regular search and its gain, per class of root (module docs "Expert
    # iteration on a slice of roots")
    "agreement_combat": ("agree_combat_sum", "combat_roots"),
    "agreement_macro": ("agree_macro_sum", "macro_roots"),
    "q_gain_combat": ("q_gain_combat_sum", "combat_roots"),
    "q_gain_macro": ("q_gain_macro_sum", "macro_roots"),
    # The asynchronous macro search (module docs): its finalized roots' argmax agreement with the policy (``macro/agreement``,
    # beside ``macro/q_gain`` through ``q_gain`` above) and their age in calls from enqueue to finalize (``async/age_steps``).
    "agreement": ("agree_sum", "roots"),
    "age_steps": ("age_steps_sum", "finalized_roots"),
    # The waypoint close (module docs): the plies from a line's fight-end row to the MAP node it closed at, per line closed there
    # (``macro/waypoint_plies`` = ``macro/waypoint_plies_sum`` over ``macro/closed/waypoint``).
    "waypoint_plies": ("waypoint_plies_sum", "closed/waypoint"),
    # The macro cutoff (module docs "The macro cutoff (delta)"): the macro roots whose target moved off the prior and, in
    # lockstep, whose acting argmax differs from the prior's, per searched macro root (``macro/`` alone: `RATIO_SCOPES`).
    "moved_share": ("moved_sum", "roots"),
    "override_share": ("override_sum", "roots"),
    # The fork close (module docs "The fork close"): the plies and the fights of the lines closed at a fork, per such line
    # (``macro/fork_plies`` = ``macro/fork_plies_sum`` over ``macro/closed/fork``; ``macro/fork_fights`` likewise).
    "fork_plies": ("fork_plies_sum", "closed/fork"),
    "fork_fights": ("fork_fights_sum", "closed/fork"),
    # The second W at the one room close (module docs of that name): the mean win probability of the lines with a value
    # (``macro/p_mean`` = ``macro/p_sum`` over ``macro/p_lines``; written under ``macro_w_net`` alone).
    "p_mean": ("p_sum", "p_lines"),
}
# A ratio written only under these prefixes (the first part of ``<prefix>``, past a leading ``expert/``; `finish_stats`): the
# two expansions share their numerator's name, and each side keeps its own ratio's name (``combat_k/expanded`` as before,
# ``macro/expanded_share``).
RATIO_SCOPES = {"expanded": ("combat_k", "combat_hard", "combat_regular"), "expanded_share": ("macro", "kind"),
                "moved_share": ("macro",), "override_share": ("macro",)}

# The expert search (module docs "Expert iteration on a slice of roots"): the `Lookahead` settings an ``expert`` dict may
# override (beside ``frac``, the fraction of the searched roots it takes), and the salt its streams are seeded with (with
# ``det_seed``, through `numpy.random.SeedSequence`; the regular search's streams are untouched).
EXPERT_OVERRIDES = frozenset({"combat_k", "horizon_turns", "max_plies", "macro_k", "macro_fights", "macro_ceiling", "macro_max_plies",
                              "macro_rollout_rooms"})
EXPERT_SALT = 0x5EED_E8_9E27

# The staged macro search (``macro_staged``; module docs "The staged macro search"): its settings with their defaults (the
# user's of 2026-11-15: the labeller's send rule, leaders and screen; the confirmation at K 384, beta 320, +3), the two test
# switches' values, a decision's outcomes (`Staged.last`'s ``status`` codes; ``staged/<name>`` counts each) and the salt
# stage 1's and the screen's streams are seeded with (with ``det_seed``; the last stage's are a plain search's of
# ``det_seed``).
STAGED_DEFAULTS = {
    "cut": 0.0004322528839111328, "send_kinds": "MAP,SHOP,EVENT", "send_acts": 2, "leaders": 3,
    "screen_k": 64, "screen_ahead": 3, "screen_beta": 1280.0,
    "confirm_k": 384, "confirm_ahead": 3, "confirm_beta": 320.0,
    "send": "rule", "screen": "on",
}
STAGED_SENDS = ("rule", "all", "none")
STAGED_SCREENS = ("on", "off")
STAGED_STATUS = ("not_sent", "stay_noled", "stay_led", "confirmed", "bad")
NOT_SENT, STAY_NOLED, STAY_LED, CONFIRMED, BAD = range(len(STAGED_STATUS))
STAGED_SALT = 0x57A6_ED5E_ED01
# The staged search's counts of a call (``staged/<name>`` in ``last``; `Staged.totals` sums them over a play): the macro
# roots stage 1 searched and each outcome's, the roots sent by each reason, each later stage's roots, lines and line rows
# (plies), and the roots a later stage's determinizer refused.
STAGED_COUNTS = ("roots", *STAGED_STATUS, "sent", "sent_gap", "sent_kind", "screen_roots", "screen_lines", "screen_plies",
                 "confirm_roots", "confirm_lines", "confirm_plies", "refused")


def parse_staged(spec) -> dict | None:
    """``macro_staged`` (module docs "The staged macro search") from its spec: None is off (None); a dict (``{}``: every
    default) gives `STAGED_DEFAULTS` under its keys, each checked: ``cut`` a finite number (the gap is sent **above** it),
    ``send_kinds`` a comma list (or a list) of out-of-combat kinds but MATCH_GAME's (`MACRO_KINDS`; empty: none) stored as
    a comma list in the order given, each once, ``send_acts`` an integer >= 0 (the acts 1..N; 0: none), ``leaders``, ``screen_k``,
    ``screen_ahead``, ``confirm_k`` and ``confirm_ahead`` integers >= 1, ``screen_beta`` and ``confirm_beta`` finite and
    >= 0, ``send`` one of `STAGED_SENDS`, ``screen`` one of `STAGED_SCREENS`. ValueError on anything else, an unknown key
    named."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(f"macro_staged (the staged macro search's settings) is a dict of {sorted(STAGED_DEFAULTS)} (an empty "
                         f"one: the defaults) or None, not {spec!r}")
    unknown = sorted(set(spec) - set(STAGED_DEFAULTS))
    if unknown:
        raise ValueError(f"macro_staged settings {unknown} are not among {sorted(STAGED_DEFAULTS)}")
    out = {**STAGED_DEFAULTS, **spec}

    def whole(key: str, low: int) -> int:
        v = out[key]
        # (a float is checked finite first: ``int`` of an infinity or a NaN, which JSON's Infinity and NaN give, raises
        # an OverflowError or a ValueError of its own)
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer)) or (isinstance(v, float) and not math.isfinite(v)) \
                or int(v) != v or v < low:
            raise ValueError(f"macro_staged: {key} must be an integer >= {low}, not {v!r}")
        return int(v)

    def number(key: str, low: float | None) -> float:
        v = out[key]
        try:  # (an integer past the floats' range: no number here)
            x = float(v) if not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating)) else math.nan
        except OverflowError:
            x = math.nan
        if not math.isfinite(x) or (low is not None and x < low):
            raise ValueError(f"macro_staged: {key} must be a finite number" + ("" if low is None else f" >= {low:g}") + f", not {v!r}")
        return x

    out["cut"] = number("cut", None)
    kinds = out["send_kinds"]
    if not isinstance(kinds, (str, list, tuple)):
        raise ValueError(f"macro_staged: send_kinds is a comma list (or a list) of out-of-combat kinds, not {kinds!r}")
    names = [k.strip() for k in (kinds.split(",") if isinstance(kinds, str) else map(str, kinds)) if k.strip()]
    bad = [k for k in names if k not in MACRO_KINDS or k in NEVER_SEARCHED]
    if bad:
        raise ValueError(f"macro_staged: send_kinds {bad} are not searched out-of-combat kinds "
                         f"({', '.join(k for k in MACRO_KINDS if k not in NEVER_SEARCHED)})")
    out["send_kinds"] = ",".join(dict.fromkeys(names))
    out["send_acts"] = whole("send_acts", 0)
    for key in ("leaders", "screen_k", "screen_ahead", "confirm_k", "confirm_ahead"):
        out[key] = whole(key, 1)
    for key in ("screen_beta", "confirm_beta"):
        out[key] = number(key, 0.0)
    if out["send"] not in STAGED_SENDS:
        raise ValueError(f"macro_staged: send is one of {STAGED_SENDS}, not {out['send']!r}")
    if out["screen"] not in STAGED_SCREENS:
        raise ValueError(f"macro_staged: screen is one of {STAGED_SCREENS}, not {out['screen']!r}")
    return out


class _Wave(dict):
    """One wave's results (`Lookahead._expand`; speed track C2). Its leaf values ``v``, line values
    ``q`` and the lines' next actions ``_acts`` come to the host with the wave's one wait for the
    GPU (`Lookahead._resolve`), on first use: reading one of them waits for that wave's leaf pass
    alone (the profile's ``actions`` site)."""

    __slots__ = ("_resolver",)

    def __missing__(self, key):
        if key in ("v", "q", "_acts") and getattr(self, "_resolver", None) is not None:
            resolve, self._resolver = self._resolver, None
            resolve(self)
            return self[key]
        raise KeyError(key)


class _Block:
    """A line set's output block (speed track C3): one buffer (pinned on the CUDA path) holding a
    wave's rows table by table, laid out per wave of ``k`` rows: every table is a C-contiguous
    ``[k, *shape]`` array (what the pool writes, `views`), the tables in ``order`` (the agent's
    first, so that a pass copies one span of bytes: `graphs.HostBatch`), each at a multiple of
    `graphs.ALIGN` bytes. ``cap`` rows of every table fit: a table of ``b`` bytes a row takes
    ``k * b`` bytes at ``k`` rows plus less than `graphs.ALIGN` of padding, so ``cap * sum(b)`` bytes
    and `graphs.ALIGN` per table hold any wave of up to ``cap`` rows (the per-table blocks' size
    before speed track C3, and a few kilobytes)."""

    def __init__(self, schema, order: list[str], cap: int, pin: bool):
        from .encoding.graphs import ALIGN

        self.align = ALIGN
        self.specs = []
        for name in order:
            dt = np.dtype(schema[name].dtype)
            shape = tuple(int(s) for s in schema[name].shape)
            self.specs.append((name, dt, TORCH_DTYPE[dt], shape, int(np.prod(shape, dtype=np.int64)) * dt.itemsize))
        self.cap, self.pin = int(cap), bool(pin)
        nbytes = self.cap * sum(b for *_, b in self.specs) + ALIGN * len(self.specs)
        self.flat_t = torch.zeros(nbytes, dtype=torch.uint8, pin_memory=pin)
        self.flat_np = self.flat_t.numpy()
        self.k = -1
        self.np: dict[str, np.ndarray] = {}
        self.layout: dict[str, tuple[int, torch.dtype, tuple[int, ...]]] = {}

    def views(self, k: int) -> dict[str, np.ndarray]:
        """The tables laid out for a wave of ``k`` rows (numpy views of the buffer)."""
        if k != self.k:
            off, a = 0, self.align
            arrays, layout = {}, {}
            for name, dt, tdt, shape, b in self.specs:
                n = k * b
                arrays[name] = self.flat_np[off : off + n].view(dt).reshape(k, *shape)
                layout[name] = (off, tdt, shape)
                off += -(-n // a) * a
            self.k, self.np, self.layout = k, arrays, layout
        return self.np

    def host(self, lo: int, hi: int, names: list[str]):
        """Rows ``lo:hi`` of the tables ``names`` for a leaf pass: the whole wave as a
        `graphs.HostBatch` (one copy to the device), a chunk of it as a dict of tensors (a copy
        per table, as before)."""
        from .encoding.graphs import HostBatch

        if lo == 0 and hi == self.k:
            return HostBatch(self.flat_t, {n: self.layout[n] for n in names}, self.k, None if self.pin else self.np)
        if not self.pin:
            return {n: torch.from_numpy(self.np[n][lo:hi]) for n in names}
        whole = HostBatch(self.flat_t, self.layout, self.k)  # torch views of the pinned buffer (pinned themselves)
        return {n: whole[n][lo:hi] for n in names}


def accumulate(acc: dict[str, float], last: dict[str, float], divisor: float = 1.0) -> None:
    """Adds one call's ``last`` to ``acc``: ``val / divisor`` summed (the mean over ``divisor``
    calls when every call is added, as ``ppo.py`` logs it), a ``*_max`` key by its maximum. Ratio
    keys are summed too and must be rewritten by `finish_stats` afterwards."""
    for name, val in last.items():
        if name.endswith("_max"):
            acc[name] = max(acc.get(name, val), val)
        else:
            acc[name] = acc.get(name, 0.0) + val / divisor


def finish_stats(stats: dict[str, float]) -> dict[str, float]:
    """Writes every `RATIOS` key from its numerator and denominator in ``stats`` (in place; also
    returned): ``<prefix>/<name>`` for each ``<prefix>/<numerator>`` present (a ratio in `RATIO_SCOPES`
    only under its prefixes), dropped where the denominator is 0 or absent. Keys without a ``/`` (the
    combat search's own) are left alone."""
    for name in list(stats):
        prefix, _, leaf = name.rpartition("/")
        if not prefix:
            continue
        parts = prefix.split("/")
        scope = parts[1] if parts[0] == "expert" and len(parts) > 1 else parts[0]  # the expert's own counters keep their scopes
        for ratio, (num, den) in RATIOS.items():
            if leaf == num and (ratio not in RATIO_SCOPES or scope in RATIO_SCOPES[ratio]):
                d = stats.get(f"{prefix}/{den}", 0.0)
                if d > 0:
                    stats[f"{prefix}/{ratio}"] = stats[name] / d
                else:
                    stats.pop(f"{prefix}/{ratio}", None)
    return stats


def kind_names(spec: str | None, names, strict: bool = True) -> set[str]:
    """The decision-kind names a ``--search-kinds`` value searches, out of ``names`` (the schema's ``decision_kind``
    enum): None, empty or "all" is every kind but `NEVER_SEARCHED`'s (MATCH_GAME); else its comma-separated parts left
    to right, each adding an alias's kinds (`KIND_ALIASES`) or a kind, and a part ``-KIND`` removing one (a no-op when it
    is not in the set): ``all,-SHOP`` is every kind but the shop's. **The result never holds a `NEVER_SEARCHED` kind**
    (module docs "The decision-kind mask"; the user, 2026-10-20): a part adding one (``MATCH_GAME``,
    ``combat,MATCH_GAME``) is refused (ValueError, `NEVER_SEARCHED_WHY`), and a part removing one (``all,-MATCH_GAME``,
    the recipes' spelling since 2026-10-15) is a no-op, accepted whatever ``names`` holds, so the old commands, a
    checkpoint's recorded ``search_kinds`` and a bridge export's ``kinds`` read as before. An alias cannot be removed
    (``-combat``, ``-all``: ValueError), nor an unknown name added or removed unless ``strict`` is False
    (`names_macro_kind`: an unknown name is kept as it is)."""
    if spec is None or spec.strip() in ("", "all"):
        return set(names) - set(NEVER_SEARCHED)
    out: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        drop = part.startswith("-")
        name = part[1:].strip() if drop else part
        if drop and name in KIND_ALIASES:
            raise ValueError(f"{part!r} in --search-kinds: an alias cannot be removed; remove kinds by name (e.g. all,-SHOP)")
        if name in NEVER_SEARCHED:
            if drop:
                continue  # never in the set: removing it is a no-op
            raise ValueError(f"{part!r} in --search-kinds: {NEVER_SEARCHED_WHY}")
        if name in KIND_ALIASES:
            alias = KIND_ALIASES[name]
            kinds = set(names) if alias is None else set(alias)
        elif name in names or not strict:
            kinds = {name}
        else:
            raise ValueError(f"unknown decision kind {name!r} in --search-kinds (have {sorted(KIND_ALIASES)} and {names})")
        out = out - kinds if drop else out | kinds
    return out - set(NEVER_SEARCHED)  # ``all`` added them


def names_macro_kind(spec) -> bool:
    """Whether a ``--search-kinds`` value searches an out-of-combat kind (`MACRO_KINDS`), by name and without a schema
    (`kind_names` over the combat and macro kinds): ``all`` (None or empty: every kind but MATCH_GAME) or a comma list
    leaving one; ``combat`` and an ``all,-MAP,...`` removing every macro kind do not. A set of codes
    (`Lookahead`'s ``kinds`` may be one) counts as searching them (the callers that refuse on it are conservative)."""
    if not isinstance(spec, str):
        return True
    return any(k in MACRO_KINDS for k in kind_names(spec, COMBAT_KINDS + MACRO_KINDS, strict=False))


def parse_kinds(spec: str | None, schema) -> frozenset[int]:
    """The decision-kind codes of a ``--search-kinds`` value (`kind_names`): an alias (`KIND_ALIASES`), a
    comma-separated list of the schema's ``decision_kind`` names, and ``-KIND`` parts removing one (left to
    right); None or "all" is every kind but MATCH_GAME, which no value names (`NEVER_SEARCHED`)."""
    names = schema.enums["decision_kind"]
    return frozenset(names.index(k) for k in kind_names(spec, names))


def searchable(codes, names) -> frozenset[int]:
    """A set of decision-kind codes (``names``: the schema's ``decision_kind`` enum) without `NEVER_SEARCHED`'s:
    what a mask given as codes, not through `parse_kinds`, searches (`Lookahead`'s ``kinds``)."""
    never = {names.index(k) for k in NEVER_SEARCHED if k in names}
    return frozenset(int(c) for c in codes) - never


# Two root actions whose per-world values agree within this in every world are one action to the
# adaptive rule and the gap diagnostic (copies of a card on the same target: identical lines).
SAME_LINE = 1e-6

# World w of a combat root is determinized with world 0's seed plus w times this (mod 2^63; the
# golden-ratio constant, odd): the determinizer hashes its seed (`determinize::run_seed`), so
# the worlds are as unrelated as fresh draws, and the combat stream advances by N a call whatever
# K or M (module docs: K worlds at combat roots).
WORLD_STRIDE = 0x9E3779B97F4A7C15


def parse_macro_k_kinds(spec) -> dict[str, int] | None:
    """The macro roots' K by decision kind (``--search-macro-k-kinds``; module docs "K by kind and the adaptive expansion at
    macro roots"): ``"KIND:K,KIND:K,..."`` (or a dict kind name -> K) as a dict, each name one of `MACRO_KINDS` but
    `NEVER_SEARCHED`'s (MATCH_GAME is refused: no K is ever spent there, module docs "The decision-kind mask") and each K
    an integer >= 1; None, an empty string or ``"none"`` is None (every macro kind at ``macro_k``)."""
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in ("", "none")):
        return None
    if isinstance(spec, str):
        items = []
        for part in spec.split(","):
            name, sep, k = part.strip().partition(":")
            if not sep:
                raise ValueError(f"--search-macro-k-kinds takes KIND:K pairs (e.g. CARD_REWARD:100,SHOP:100), not {part.strip()!r}")
            items.append((name.strip(), k.strip()))
    else:
        items = list(dict(spec).items())
    out: dict[str, int] = {}
    for name, k in items:
        if name in NEVER_SEARCHED:
            raise ValueError(f"--search-macro-k-kinds: {name}: {NEVER_SEARCHED_WHY}")
        if name not in MACRO_KINDS:
            have = ", ".join(m for m in MACRO_KINDS if m not in NEVER_SEARCHED)
            raise ValueError(f"--search-macro-k-kinds: {name!r} is not an out-of-combat kind (have {have})")
        if name in out:
            raise ValueError(f"--search-macro-k-kinds names {name} twice")
        try:
            kk = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"--search-macro-k-kinds: {name}'s K must be an integer, not {k!r}") from None
        if kk != float(k) or kk < 1:
            raise ValueError(f"--search-macro-k-kinds: {name}'s K must be an integer >= 1, not {k!r}")
        out[name] = kk
    return out or None


def format_macro_k_kinds(kinds: dict[str, int] | None) -> str | None:
    """`parse_macro_k_kinds`' inverse, in `MACRO_KINDS` order (None for None)."""
    return None if not kinds else ",".join(f"{k}:{kinds[k]}" for k in MACRO_KINDS if k in kinds)


def macro_world_seeds(draw: np.ndarray, worlds: int) -> np.ndarray:
    """The determinization seeds ``[N, worlds]`` of macro roots from a call's draw ``[N, K0]`` (the macro stream's ``(n,
    macro_k)`` draw, `Lookahead._improve_call`): worlds below K0 are the draw's own (the search of before), world ``w >= K0``
    is world 0's seed plus ``w * WORLD_STRIDE`` mod 2^63 (the combat roots' rule; the determinizer hashes its seed), so an
    env's first worlds are the same whatever its K, and the stream advances by ``N * macro_k`` a call whatever the kinds'
    K or the expansion's M (module docs "K by kind and the adaptive expansion at macro roots")."""
    k0 = draw.shape[1]
    if worlds <= k0:
        return draw[:, :worlds]
    extra = (draw[:, :1] + np.arange(k0, worlds, dtype=np.uint64)[None, :] * np.uint64(WORLD_STRIDE)) & np.uint64((1 << 63) - 1)
    return np.concatenate([draw, extra], 1)


def reroll_seeds(det: np.ndarray, n: int) -> np.ndarray:
    """The determinization seeds ``[L, n]`` of the rerolls of combat lines (module docs "The win-probability mode of the
    combat search"; `Lookahead._reroll_gen`): copy ``j`` of a line takes a hash of **its root world's determinization seed**
    (``det`` ``[L]`` uint64: `Lookahead._improve_gen`'s seed of the line's env and world) **and ``j``, and of nothing
    else**: no stream is drawn (a play journal's resume is untouched: `Lookahead.rng_state`), and every line of a root's
    world, whatever its option, its ply and the call's other roots, redraws with the same ``n`` seeds (common random numbers
    across the options). The hash is splitmix64's finalizer of ``(det ^ REROLL_SALT) + (j + 1) * WORLD_STRIDE``, below 2^63
    as every seed here (the determinizer hashes its seed again: `determinize::run_seed`)."""
    with np.errstate(over="ignore"):
        x = (np.asarray(det, dtype=np.uint64)[:, None] ^ np.uint64(REROLL_SALT)) \
            + np.arange(1, n + 1, dtype=np.uint64)[None, :] * np.uint64(WORLD_STRIDE)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x & np.uint64((1 << 63) - 1)


def improved_value(score: torch.Tensor, q: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """The improved policy's value per row (module docs "The improved root value"): ``sum_a pi'(a) q(a)`` with
    ``pi' = softmax(score)`` over the row's ``legal`` options alone (the search passes the options with a searched q),
    ``q`` the values the scores were built from; ``score``, ``q`` ``[N, A]``, ``legal`` bool ``[N, A]``; returns ``[N]``
    (``score``'s dtype), NaN at a row with no option."""
    p = torch.softmax(score.masked_fill(~legal, float("-inf")), -1)
    v = (p * torch.where(legal, q, torch.zeros_like(q))).sum(-1)
    return torch.where(legal.any(-1), v, torch.full_like(v, float("nan")))


def _best_two(q: np.ndarray, qbar: np.ndarray, root: np.ndarray):
    """The root actions grouped by root, each group's actions in descending ``qbar``: the sort
    order ``[P]``, the groups' starts into it and their sizes (the roots in ascending order), and
    per group its best action ``i1`` and the best action distinct from it ``i2`` (`SAME_LINE`;
    NaN worlds alike), with ``has2`` saying which groups have one (``i2`` is ``i1`` there)."""
    order = np.lexsort((-qbar, root))
    r = root[order]
    if len(r) == 0:
        z = np.zeros(0, dtype=np.int64)
        return order, z, z, z, z, np.zeros(0, dtype=bool)
    starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    counts = np.diff(np.r_[starts, len(r)])
    i1 = order[starts]
    grp = np.repeat(np.arange(len(starts)), counts)
    same = np.isclose(q[order], q[i1[grp]], rtol=0.0, atol=SAME_LINE, equal_nan=True).all(1)
    pos = np.where(same, len(order), np.arange(len(order)))
    first = np.minimum.reduceat(pos, starts)
    has2 = first < len(order)
    i2 = np.where(has2, order[np.minimum(first, len(order) - 1)], i1)
    return order, starts, counts, i1, i2, has2


# The adaptive expansion's contenders and standard error (module docs "The expansion's contenders and standard error"; ``expand_rule``,
# ``expand_se``; ``ppo.py --search-expand-rule``, ``--search-expand-se``): the two best distinct options by ``q_bar`` ("q", the
# rule of before), by the improved score in q units ``q_bar + l / beta`` ("score"), or either pair firing ("union"); the gap's
# standard error from the two options' own deviations as if independent ("unpaired", before) or from their per-world
# differences over the shared worlds ("paired").
EXPAND_RULES = ("q", "score", "union")
EXPAND_SES = ("unpaired", "paired")


def combat_k_fire(
    q: np.ndarray, root: np.ndarray, c: float, offset: np.ndarray | None = None, *, logit: np.ndarray | None = None,
    beta: float | None = None, se: str = "unpaired", rules=None,
) -> dict[str, np.ndarray]:
    """Whether each root of ``root [P]`` fires under each expansion rule (`EXPAND_RULES`; module docs "The expansion's
    contenders and standard error"), from the root actions' per-world line values ``q [P, K]`` (K >= 2), ``offset [P]`` (the free-kill root
    term, None without one) and ``logit [P]`` with ``beta`` (the improved score's prior per root action and its weight:
    ``l + beta * q_bar`` is the score, so ``q_bar + l / beta`` ranks the options as the decision does, in q units).
    A root fires under a pair of contenders when their margin lies under ``c`` standard errors (``se``: `EXPAND_SES`),
    ``q_bar = mean_k q + offset`` throughout:

    - "q": the two best distinct actions by ``q_bar``, the margin ``q_bar1 - q_bar2``;
    - "score": the two best distinct actions by ``q_bar + logit / beta``, the margin the keys' difference (the logits carry
      no sampling noise: the standard error is the ``q_bar`` difference's alone);
    - "union": the "q" pair fires or the "score" pair does;
    - "unpaired" ``sqrt((s1^2 + s2^2) / K)`` (``s`` the unbiased deviation across the worlds), "paired" the unbiased
      deviation of the per-world differences ``q[a1] - q[a2]`` over ``sqrt(K)``.

    Two actions with the same values in every world (`SAME_LINE`: copies of a card) are one action under every rule (the
    ranking key is `_best_two`'s ``qbar``, the per-world ``q`` its test), so a root whose actions are all alike never
    fires, nor one with a single action. ``rules``: the rules to answer (None: "q", and "score" and "union" when ``logit``
    is given and ``beta > 0``). Returns ``{rule: bool [P]}``, each root action flagged when its root fires."""
    rules = (("q", "score", "union") if logit is not None and beta is not None and beta > 0 else ("q",)) if rules is None else tuple(rules)
    for r in rules:
        if r not in EXPAND_RULES:
            raise ValueError(f"the expansion's rule must be one of {EXPAND_RULES}, not {r!r}")
    if se not in EXPAND_SES:
        raise ValueError(f"the expansion's standard error must be one of {EXPAND_SES}, not {se!r}")
    P, K = q.shape
    if P == 0 or K < 2:
        return {r: np.zeros(P, dtype=bool) for r in rules}
    qbar = q.mean(1, dtype=np.float64) + (0.0 if offset is None else offset)
    sd: list[np.ndarray] = []  # the per-action deviations, computed once ("unpaired")

    def fires(key: np.ndarray) -> np.ndarray:
        _, _, _, i1, i2, has2 = _best_two(q, key, root)
        i1, i2 = i1[has2], i2[has2]
        if se == "unpaired":
            if not sd:
                sd.append(q.std(1, ddof=1, dtype=np.float64))
            s = sd[0]
            close = key[i1] - key[i2] < c * np.sqrt((s[i1] ** 2 + s[i2] ** 2) / K)
        else:
            close = key[i1] - key[i2] < c * ((q[i1] - q[i2]).std(1, ddof=1, dtype=np.float64) / np.sqrt(K))
        return np.isin(root, root[i1[close]])

    out: dict[str, np.ndarray] = {}
    if "q" in rules or "union" in rules:
        out["q"] = fires(qbar)
    if "score" in rules or "union" in rules:
        if logit is None or beta is None or not beta > 0:
            raise ValueError(f"the expansion's rules 'score' and 'union' rank the options by q_bar + logit / beta: they need the "
                             f"logits and beta > 0, not logit {'None' if logit is None else 'given'} and beta {beta}")
        logit = np.asarray(logit, dtype=np.float64)
        if logit.shape != (P,):
            raise ValueError(f"logit must hold one value per root action ({P}), not shape {logit.shape}")
        out["score"] = fires(qbar + logit / float(beta))
    if "union" in rules:
        out["union"] = out["q"] | out["score"]
    return {r: out[r] for r in rules}


def combat_k_expand(
    q: np.ndarray, root: np.ndarray, c: float, offset: np.ndarray | None = None, *, logit: np.ndarray | None = None,
    beta: float | None = None, rule: str = "q", se: str = "unpaired",
) -> np.ndarray:
    """The variance-adaptive expansion's rule (module docs) on the root actions' per-world line
    values ``q [P, K]`` (root action ``p`` on each of its K worlds, K >= 2) of the roots ``root [P]``
    (an id per root action: its env) and ``offset [P]`` (the free-kill root term, 0 without one):
    by default (``rule`` "q", ``se`` "unpaired", the rule of before) a root whose two best distinct actions by their mean
    ``q_bar = mean_k q + offset`` lie within ``c * sqrt((s1^2 + s2^2) / K)`` of each other (``s`` the unbiased standard
    deviation across the worlds) is expanded; ``rule`` "score" or "union" (with ``logit [P]`` and ``beta``) and ``se``
    "paired" are `combat_k_fire`'s. Two actions with the same values in every world (`SAME_LINE`: copies
    of a card) are one action here, so a root whose actions are all alike is never expanded, nor
    is one with a single action. Returns a bool per root action: whether its root is expanded."""
    return combat_k_fire(q, root, c, offset, logit=logit, beta=beta, se=se, rules=(rule,))[rule]


def combat_k_c_of_flip(p: float) -> float:
    """The adaptive expansion's threshold ``c`` (standard errors of the best-two gap) of a one-sided
    tail probability ``p`` (``ppo.py --search-combat-k-flip``; module docs "The expansion threshold
    as a probability"): ``c = Phi^-1(1 - p)``, the inverse standard normal CDF, so a root is expanded
    when the chance that its second-best action is really the best exceeds ``p`` under the normal
    model. p 0.2420 is c 0.6999, 0.1587 is 0.9998, 0.0228 is 1.9991. Needs 0 < p < 0.5 (p 0.5 is
    c 0, above it c < 0)."""
    from statistics import NormalDist

    p = float(p)
    if not 0.0 < p < 0.5:
        raise ValueError(f"the expansion's flip probability must lie in (0, 0.5) (c = Phi^-1(1 - p) > 0), not {p}")
    return NormalDist().inv_cdf(1.0 - p)


def combat_k_stats(q: np.ndarray, root: np.ndarray, offset: np.ndarray | None = None) -> dict[str, float]:
    """The ``combat_k/`` world diagnostics (module docs) of the lines' values ``q [P, W]`` (root
    action ``p`` on its worlds; NaN where it has fewer than W, at least two everywhere) of the roots
    ``root [P]`` with ``offset [P]`` (the free-kill root term): the sums and counts whose ratios
    `finish_stats` makes (`RATIOS`): ``roots``; ``world_roots`` (with at least two actions) and
    ``world_differs`` (those whose best action by the per-world ``q`` (the offset included: the
    actions as the target sees them) differs between two worlds); ``gap_roots`` (with two distinct
    actions, as `combat_k_expand` tells them) and ``gap_sum`` (their two best distinct actions'
    ``q_bar`` apart); ``q_std_best_sum`` (the across-world standard deviation at the best action
    by ``q_bar``, over the roots); ``q_std_sum`` and ``q_std_n`` (over every root action). Under ``combat_v_net``
    (module docs "The win-probability mode of the combat search") a world may have no value: a root action with fewer than
    two valued worlds has no deviation and one with none no ``q_bar``; they are left out of the deviation's and the gap's
    sums and counts (a NaN there would be every later call's: `accumulate` sums). Without the mode every term is finite
    and the numbers are those of before."""
    P, W = q.shape
    if offset is not None:
        q = q + np.asarray(offset, dtype=np.float64)[:, None]
    with warnings.catch_warnings():  # (a root action none or one of whose worlds has a value, under ``combat_v_net`` alone: NaN, unwarned)
        warnings.simplefilter("ignore", RuntimeWarning)
        qbar = np.nanmean(q, 1)
        s = np.nanstd(q, 1, ddof=1)
    order, starts, counts, i1, i2, has2 = _best_two(q, qbar, root)
    multi = counts >= 2
    differs = np.zeros(len(starts), dtype=bool)
    best0 = None
    for w in range(W):  # the best action of every root in world w, against world 0's
        key = np.where(np.isnan(q[:, w]), np.inf, -q[:, w])
        best_w = np.lexsort((key, root))[starts]
        has = ~np.isnan(q[best_w, w])
        if w == 0:
            best0 = best_w
        else:
            differs |= has & (best_w != best0)
    gap = qbar[i1[has2]] - qbar[i2[has2]]
    return {
        "combat_k/roots": float(len(starts)),
        "combat_k/world_roots": float(multi.sum()),
        "combat_k/world_differs": float((differs & multi).sum()),
        "combat_k/gap_roots": float(np.isfinite(gap).sum()),
        "combat_k/gap_sum": float(np.nansum(gap)),
        "combat_k/q_std_best_sum": float(np.nansum(s[i1])),
        "combat_k/q_std_sum": float(np.nansum(s)),
        "combat_k/q_std_n": float(np.isfinite(s).sum()),
    }


class Lookahead:
    """One-step lookahead on ``env``'s pool for ``agent`` (module docs). ``tables`` are the
    observation tables the agent reads; the reward (``reward="combat"``, ``"act"`` or ``"run"``
    with ``win_bonus`` and ``progress``, the run's ``act_bonus``, or ``"events"`` with
    ``weights``) must be the trainer's. The
    reward state per env is kept here: `reset` from the first observations, `advance` after every
    env step. ``kinds`` is the set of decision-kind codes searched or a ``--search-kinds`` value (`parse_kinds`;
    None: all), never MATCH_GAME's (`NEVER_SEARCHED`: codes given directly lose it, module docs "The decision-kind
    mask"); the out-of-combat ones among them get the combat-start horizon with ``macro_k``,
    ``macro_max_plies`` (56 since 2026-11-02, 24 before: a run's own value comes through `eval.search_kw_of`, a run recording
    none playing 24) and ``macro_beta`` (None: ``beta``). ``cap_terminal``
    (``ppo.py --search-cap-terminal``, opt-in; never wired from ``--cap-terminal``, so a run's
    search stays the one of before): a child cut by the turn cap or the decision cap ends its
    line without the value head's bootstrap, under every horizon, as ``--cap-terminal 1`` values
    the episode's cut; off, it is bootstrapped like any truncation. ``refused_surrogate``
    (``ppo.py --search-refused surrogate``; the default under ``--reward run``): a combat root the
    determinizer refused is flagged in ``last_unsearched`` like an out-of-combat one, so its row
    keeps the PPO surrogate; off (``self``, every other run's), it acts by the policy alone and its
    target is the policy itself, as before. Under Runic Dome only, until the determinizer
    regenerates Acts 2-3: a run episode's Act 2-3 roots are all refused (sts_env's run episodes,
    schema 1.13), so without it a run's later-act combat rows would train on no policy gradient.
    ``heart``: the run reward of heart runs (`rewards.RunReward`: ``B`` only for killing the
    Heart, read from a child's ``ep_stats.heart_killed``); None (the default) follows the env's
    own config (`rewards.plays_final_act`), so the lines score the episodes the env plays, as the
    trainer's reward does. ``chains`` (``"step"``, the default, or ``"semi"``), ``c_w`` and
    ``macro_hp_scale``: the two chains' leaf pricing (module docs; ``ppo.py --chains``, ``--c-w``,
    ``--macro-hp-scale``). ``combat_k`` (K, 1: the search of before), ``combat_k_max`` (M, 0: no
    expansion; else M > K >= 2) and ``combat_k_c`` (c > 0): K worlds at combat roots and the
    variance-adaptive expansion (module docs; ``ppo.py --search-combat-k``, ``--search-combat-k-max``,
    ``--search-combat-k-c``); K > 1 refuses ``depth`` 2. ``horizon_turns`` (N, 1: the turn horizon of
    before): a turn-horizon line closes at the first decision whose turn exceeds the root's by N
    (module docs "The combat horizon of N turns"; ``ppo.py --search-horizon-turns``); N > 1 needs
    ``horizon="turn"`` and ``depth`` 1. ``combat_exit`` (``"w"``, the default, or ``"const_diff"``),
    ``combat_exit_const`` (C) and ``combat_exit_reset`` (the items y° resets): the combat lines' exit
    term (module docs "The combat exit term"; ``ppo.py --combat-exit*``); ``const_diff`` needs
    ``chains="semi"`` and ``c_w`` 1; ``"const"`` (module docs "The constant alone") values such a leaf ``C`` alone, with no
    tracker and no exit pass, under the same two conditions. ``exit_snapshots``: the driver's `combat_exit.ExitSnapshots`
    (the trainer's), else the search keeps its own (``exit_snap``), which the driver observes after
    every env step. ``macro_leaf`` (``"combat_start"``, the default, or ``"fight_end"``),
    ``macro_rollout_rooms`` (``"all"``, ``"elite_boss"`` or ``"to_elite_boss"``, the dynamic leaf of module docs "The dynamic
    leaf"; both need ``fight_end``), ``macro_ceiling``
    (the total plies of a macro line, at least ``macro_max_plies + 1``), ``macro_prior_temp`` (T > 0,
    1.0: the score of before) and ``macro_act_temp`` (None: the action is chosen by the target score; else
    T_act > 0, the macro roots' acting score ``l / T_act + beta * q`` in ``last_act_score``): the macro lines'
    rollout leaf, their ply accounting and the macro roots' prior and acting temperatures (module docs "The
    rollout leaf, the ply accounting and the prior temperature"; ``ppo.py --search-macro-leaf``,
    ``--search-macro-rollout-rooms``, ``--search-macro-ceiling``, ``--search-macro-prior-temp``,
    ``--search-macro-act-temp``); ``macro_delta`` (finite, >= 0; 0.0, the default: the search of before bit for bit) the
    macro cutoff, the macro roots' score reading ``q_max`` at every option within delta of the best (module docs "The
    macro cutoff (delta)"; ``ppo.py --search-macro-delta``); ``fight_end`` under ``chains="semi"`` refuses ``stacks="two"`` (its
    macro stack's logits are not the policy's in a fight). ``macro_fights`` (N, 1: the ``fight_end`` leaf of before): a
    ``fight_end`` line closes at the first decision out of combat after its N-th fight (module docs "The N-fight rollout
    leaf"; ``ppo.py --search-macro-fights``); N >= 2 needs ``macro_leaf="fight_end"`` and ``macro_rollout_rooms`` ``"all"`` or
    ``"to_elite_boss"`` (which also closes a line after its first ELITE or BOSS fight). ``macro_waypoint`` (False: the closes
    of before; ``ppo.py --search-macro-waypoint``): the waypoint close (module docs "The waypoint close": a ``fight_end`` line
    meeting its close condition runs on to the next MAP decision and closes there, ``waypoint``; the cap's lines too, ``cap``;
    the ceiling's valued at the last waypoint passed); needs ``macro_leaf="fight_end"`` and, where an out-of-combat kind is
    searched, the env's afterstate nodes (`forced_rows`). ``macro_fork`` (False: the closes of before; ``eval.py
    --search-macro-fork``, play time only): the fork close (module docs "The fork close": a ``fight_end`` line closes at a
    MAP fork after its ``macro_fights``-th fight or at a new act's first map choice, ``fork``, never at a fight's end nor at
    the cap; the ceiling's cut valued at the last waypoint passed); needs ``macro_leaf="fight_end"``,
    ``macro_rollout_rooms="all"``, not ``macro_waypoint``, and the afterstate nodes as the waypoint close does.
    ``macro_one_room`` (False: the closes of before; ``eval.py --search-macro-one-room``, play time only): the one room close
    (module docs "The one room close": a ``fight_end`` line closes at the first map selection screen it stands at once it
    has left its root's own, ``one_room``, never at a fight's end, at a done room's Proceed row nor at the cap; the ceiling's
    cut its rewards alone); needs ``macro_leaf="fight_end"``, ``macro_rollout_rooms="all"``, neither ``macro_waypoint`` nor
    ``macro_fork``, and the afterstate nodes as they do; ``macro_fights`` is not read under it.
    ``macro_w_net`` (None: the search of before; ``eval.py --search-macro-w-net``, play time and the labeller only): the second
    W at the one room close (module docs of that name: a win-logit network, or the path of a W fit's checkpoint, values each
    line at its one room close and the macro q is a win probability; needs ``macro_one_room`` or ``macro_ahead``);
    ``macro_w_net_pass`` ("wave", the default: its closing rows' pass on each wave; "call", a speed setting: one pass per
    call over the call's distinct closing rows, the logits the same up to float32 rounding; module docs).
    ``macro_one_world`` (False: every option runs its K worlds, the search of before; ``eval.py --search-macro-one-world``, a
    speed setting): one world for world-independent lines (module docs of that name: under ``macro_one_room`` at a fixed K
    an option whose world-0 line keeps its determinized root's world signature takes that line for all K worlds).
    ``macro_ahead`` (None: the closes of before; ``eval.py --search-macro-ahead``, play time only): the floors ahead close
    (module docs of that name: M >= 1, a ``fight_end`` line closes at the first map selection screen whose floor is at least
    its root's + M; the one room close's machinery and values; refused beside the other close rules). ``macro_wp_log`` (False:
    nothing recorded, the search of before), ``macro_wp_sink`` (None, or a callable ``sink(tables, meta)``),
    ``macro_wp_tables`` (None: `names`, the agent's own tables with ``mask`` and the rule's ``monsters``; else the
    observation tables the sink gets) and ``macro_wp_obs_base`` (0: the first id of the rows handed to the sink; a process's
    own range where several write one store): the waypoint log (module docs "The waypoint log": under one of the
    MAP-node close rules, a record per MAP decision each macro line stands at in ``last_macro["wp_log"]``, those rows'
    observation tables to the sink, and each line's episode end in the line table); a diagnostic, never the checkpoint's
    nor `eval.search_kw_of`'s.
    ``combat_hard`` (None: one class of combat roots; a spec ``k=K,turns=N,plies=P`` or its dict, `parse_combat_hard`;
    ``eval.py --search-combat-hard``, play time only): the combat search by room (module docs of that name: the roots in an
    ELITE or a BOSS room or in Act 4 get K worlds, N turns and P plies in a line set of their own, and their own adaptive
    expansion from the spec's ``k_max`` and ``c``; the others ``combat_k``, ``horizon_turns``, ``max_plies``, ``combat_k_max``
    and ``combat_k_c``); needs ``horizon="turn"`` and ``depth`` 1.
    ``w_at_x0`` (True: the macro critic is trained at fights' first decisions; ``ppo.py --macro-x0-node``): False
    (``chains="semi"`` only) refuses ``macro_leaf="combat_start"`` and ``macro_rollout_rooms="elite_boss"`` when an out-of-combat kind is
    searched and values a macro line the ceiling cuts inside a fight by its rewards alone (module docs "The
    x0-free macro critic"). ``macro_k_kinds`` (a dict kind name -> K, or `parse_macro_k_kinds`' string; None: every
    macro kind at ``macro_k``), ``macro_k_max`` (M, 0: no expansion; else M > ``macro_k`` >= 2 and every listed K >= 2)
    and ``macro_k_c`` (c >= 0): the macro roots' K by decision kind and the adaptive expansion of a close root to M worlds
    (module docs "K by kind and the adaptive expansion at macro roots"; ``ppo.py --search-macro-k-kinds``,
    ``--search-macro-k-max``, ``--search-macro-k-c``). ``expand_rule`` (`EXPAND_RULES`: ``"q"``, the default, ``"score"`` or
    ``"union"``) and ``expand_se`` (`EXPAND_SES`: ``"unpaired"``, the default, or ``"paired"``): the adaptive expansion's
    contenders and standard error at combat and macro roots alike (`combat_k_fire`; module docs "The expansion's
    contenders and standard error"; ``ppo.py --search-expand-rule``, ``--search-expand-se``); the defaults are the rule of before, bit for bit;
    "score" and "union" need beta > 0 (``macro_beta`` at macro roots) where an expansion is on. ``pool_ahead`` (0 or 1; ``ppo.py --search-pool-ahead``): a chunked wave's next
    chunk is expanded on a worker thread while this one's leaf pass launches (module docs "The pool one
    chunk ahead"; speed only, bit for bit). ``expert`` (None, the default: the search above bit for bit; ``ppo.py
    --expert-frac``): a dict with ``frac`` in (0, 1] and `EXPERT_OVERRIDES` (``combat_k``, ``horizon_turns``, ``max_plies``,
    ``macro_k``, ``macro_fights``, ``macro_ceiling``, ``macro_max_plies``, ``macro_rollout_rooms``): the expert search (`Expert`, a second `Lookahead`
    built from these settings with the overrides) `improve` runs on that fraction of the searched roots after the regular
    search, its rows replacing theirs (module docs "Expert iteration on a slice of roots"); ``frac`` 0 is None.
    ``floor_refund`` (False, the default: the search of before; ``ppo.py --floor-refund``): the reward rules' floor refund at
    a line's lost end (module docs "The floor refund"), the trainer's: the macro lines' rule always, ``rule`` as
    `rewards.combat_refund` says for ``chains`` and ``combat_exit``; the expert takes the base's.
    ``combat_charges`` (``""``, the default: none; a comma list of ``potions``, ``gold``, ``max_hp``; ``ppo.py
    --combat-charges``) and ``charges`` (the driver's `combat_charges.CombatCharges`, with its price table; None: the search
    keeps its own, which the driver observes after every env step): the combat lines' in-line charges, hallway fights only
    (module docs "The combat charges"); any item needs ``const_diff`` and the item among ``combat_exit_reset``'s, ``gold``
    the env's ``gold_escrow``. ``macro_one_pass`` (False, the default: the passes of before; ``ppo.py
    --search-macro-one-pass``): under the W tower with the x0-free critic the macro waves' leaf pass runs ``stack="macro"``
    (one replay, the tower on every row) instead of the routed pass (two replays split by ``scalars.turn``): the same
    values up to batch composition, and W instead of V at the rare rows an engine error or an UNIMPLEMENTED cut makes a
    line read inside a fight (as before the tower; ``macro_stack``; module docs "The macro waves' one pass"). Beside
    ``macro_w_net`` the one replay is the tower-less stack (``stack="combat"``: a line reads the policy's logits alone;
    not under ``macro_wp_log``, whose records hold the wave's W, nor for a policy with a V tower). Speed only otherwise;
    never the checkpoint's. ``macro_staged`` (None, the default: the search above bit for bit; ``critic_rows --search-kw``'s
    key, play time only): a dict of `STAGED_DEFAULTS`' settings (`parse_staged`; ``{}``: the defaults): the staged macro
    search (module docs of that name: this search is stage 1; `Staged`, built from these settings, screens the macro roots
    the send rule sends and confirms the challengers that lead, and `improve`'s acting scores play greedy unless a switch
    is confirmed); needs an out-of-combat kind searched, ``macro_leaf="fight_end"`` and ``macro_rollout_rooms="all"``;
    refused beside ``macro_async``, the expert search, ``macro_delta`` above 0 and an acting temperature other than the
    prior's. ``combat_v_net``, ``combat_w_net`` and ``combat_rerolls`` (None, the default: the search above bit for bit;
    ``eval.py --search-combat-v-net``, ``--search-combat-w-net``, ``--search-combat-rerolls``, ``critic_rows --search-kw``'s
    keys, play time only): the win-probability mode of the combat search (module docs of that name): two win-logit networks
    (`wnet.WNet`'s contract, or fits' checkpoint paths), V read at the combat lines' turn-boundary closes and W at the map
    selection screens the rerolls of a fight-winning line reach, and the rerolls N (4 when not given; 0: no redraw); a
    combat line's value, the combat roots' q and their improved root value are then win probabilities, ``beta`` their
    scale; both networks are required together, and everything in the reward's units is refused beside them
    (`_combat_v_setup`). ``v_rows`` (``"all"``, the default: the search above bit for bit; ``"turn_start"``, ``ppo.py --v-rows
    turn_start``: module docs "V at the turn starts only"): a combat line still open at its ply bound plays on to the turn
    boundary, so the lines read V at turn starts alone; needs ``horizon="turn"`` and ``depth`` 1. ``w_rows`` (``"all"``, the
    default; ``"map"``, ``ppo.py --w-rows map``: module docs "W at the map selection screens only"): a guard alone, the macro
    lines must close at a map selection screen (``macro_one_room`` or ``macro_ahead``) where an out-of-combat kind is
    searched; it changes no line. ``combat_exit_w_net`` and ``combat_exit_w_scale`` (None, the default: the search above bit for bit;
    ``eval.py --search-combat-exit-w-net``, ``--search-combat-exit-w-scale``, ``critic_rows --search-kw``'s keys, play time
    only): the separate W in the combat exit term (module docs of that name): a win-logit network (`wnet.WNet`'s contract, or
    a W fit's checkpoint path) and the multiplier (the user's 4; required with the network), every W difference of the exit
    term and of the combat charges ``scale * sigmoid(z(a)) - scale * sigmoid(z(b))`` through it (`wnet.ScaledW`), the
    policy's own W head not run for them; needs ``combat_exit="const_diff"``, refused beside ``combat_v_net`` and with an
    out-of-combat kind searched without ``macro_w_net``; a driver's ``charges`` must price with the same separate W."""

    # The combat exit term's tracker (``combat_exit="const_diff"``), None otherwise: a class default, so
    # the flag-off paths read None whatever built the object.
    exit_snap: ExitSnapshots | None = None
    # The separate W in the combat exit term (``combat_exit_w_net``: a `wnet.ScaledW`), None otherwise: a class default too.
    exit_w = None
    # A diagnostic a caller turns on (``la.line_diag = True``; off: nothing recorded, the search of before): per combat
    # line set under the turn horizon, ``last_line_close`` then lists dicts of per-line numpy arrays, root-action-major as
    # `_lines_gen` lays the lines out: ``par`` and ``act`` (the root env and action), ``close`` (`LINE_CLOSE` codes: how
    # the line closed), ``outcome`` (the env's outcome code at the close, -1 where the episode went on), ``ply`` (the ply
    # that closed it, 0 at wave 1) and ``q`` (the line's value). For the measurements that need a line's close beside its
    # value (notes/design.md "A run-ending kill is terminal": a kill's close under the env of before and under the rule).
    line_diag: bool = False
    last_line_close: list[dict] | None = None
    # A recorder a caller sets (``la.line_record = {}``; None, the default: nothing recorded, the search of before bit for
    # bit): per combat line set ``g`` of the turn horizon (`_to_boundary_gen`), ``line_record[g] = (ret, cut)``, per line
    # as `_lines_gen` lays the lines out: ``ret`` the rewards along the line (float32; the leaf's value is ``q - ret`` at
    # gamma 1) and ``cut`` whether the ply bound ended it (an END TURN forced there, or past it under ``v_rows``
    # ``"turn_start"``, where the line's own action was another; or still open after the bound). A second line set of the
    # same ``g`` in one call (the adaptive expansion's) replaces the first's entry. `sts_train.citer.labels` reads it (the
    # clean combat targets' per-line record, which the kit's generator took by patching this function's source).
    line_record: dict | None = None
    # The combat charges' tracker (``combat_charges``; module docs "The combat charges"), None otherwise: a class default
    # too, so the flag-off paths read None whatever built the object.
    charges: CombatCharges | None = None
    # The macro lines' leaf, ply ceiling and prior temperature (module docs): class defaults too, the
    # search of before, so an object built without `__init__` (the line generators' synthetic tests)
    # runs the paths of before.
    macro_leaf: str = "combat_start"
    macro_rollout_rooms: str = "all"
    macro_ceiling: int = 400
    macro_prior_temp: float = 1.0
    # The acting temperature (module docs "The rollout leaf, the ply accounting and the prior temperature"): None, the
    # action chosen by the target score; the last call's acting score (`improve`'s returned tensor itself when None).
    macro_act_temp: float | None = None
    last_act_score: torch.Tensor | None = None
    # The macro cutoff (module docs "The macro cutoff (delta)"): 0.0, the raw q in the macro roots' score, the search of before.
    macro_delta: float = 0.0
    macro_fights: int = 1  # the fights a fight_end line plays before it closes (module docs "The N-fight rollout leaf")
    # The waypoint close (module docs "The waypoint close"): off, the closes of before; the MAP and COMBAT_REWARD kind codes it
    # reads, and per line of the last line set its plies from the fight's end to its close and the waypoints it passed.
    macro_waypoint: bool = False
    macro_waypoint_map: bool = False  # (its ceiling fallback at the last MAP node alone, never at a fight's y': module docs)
    _map_code: int = -1
    _reward_code: int = -1
    _macro_line_wp: tuple[np.ndarray, np.ndarray] | None = None
    # The fork close (module docs "The fork close"): off, the closes of before; per line of the last line set whether it
    # closed at a new act's first map choice (rule (c)).
    macro_fork: bool = False
    _macro_line_fork: np.ndarray | None = None
    # The one room close (module docs "The one room close"): off, the closes of before. ``_map_close``: one of the two rules
    # that close a line at a MAP decision alone (the fork close, the one room close: no close at a fight's end nor at the
    # cap, `_fork_close`'s turn in both walkers); ``_wp_on``: a close rule that keeps the waypoint record (those two and the
    # waypoint close).
    macro_one_room: bool = False
    # The second W at the one room close (module docs of that name): None, the search of before; else the win-logit network
    # (`wnet.WNet`'s contract), the tables it reads, and the last line set's logits at its one room closes (NaN elsewhere).
    macro_w_net = None
    macro_w_net_pass = "wave"  # (its passes: one per wave, or "call": one per call, the distinct closing rows; module docs)
    _w_store: dict | None = None  # ("call": per line set, the closing rows' tables kept for `_w_net_call`)
    # The win-probability mode of the combat search (module docs of that name): None, the search of before (class defaults:
    # an object built without `__init__` runs the paths of before); else the win-logit network read at the lines' turn
    # boundaries (`wnet.WNet`'s contract), the tables it reads, per line set the closing rows' tables kept for its one pass
    # a call, the rows that pass ran, the W network read at the rerolls' map selection screens, the rerolls N, the helper
    # `Lookahead` whose one room close's walker plays the rerolled copies (`_reroll_gen`) and the call's counts.
    combat_v_net = None
    combat_w_net = None
    combat_rerolls: int = 0
    _cv_names: list[str] | None = None
    _cv_store: dict | None = None
    _cv_distinct = 0
    _reroll: "Lookahead | None" = None
    _pw_stats: dict | None = None
    # The world check (module docs of that name): off, nothing is read; its closing rows per line set while a call runs.
    macro_world_check: bool = False
    # One world for world-independent lines (module docs of that name): off, every option runs its K worlds (the search of
    # before); ``_ow_all``: the codes of `ONE_WORLD_ALL_KINDS`.
    macro_one_world: bool = False
    _ow_all: np.ndarray | None = None
    g_ow: int = 2
    _wc_store: dict | None = None
    _wc_trail: dict | None = None  # (per line set: each wave's row fingerprints and actions, for a miss's diagnosis)
    _wc_names: list[str] | None = None
    _w_distinct = 0
    _w_ran: dict | None = None  # (per line set: the rows its last `_w_net_call` ran; `_reroll_gen`'s count, the sets' walks interleaving)
    _w_names: list[str] | None = None
    _macro_line_wz: np.ndarray | None = None
    # The floors ahead close (module docs "The floors ahead close"): None, the closes of before; else M >= 1, a line closes at
    # the first map selection screen whose floor is at least its root's + M. ``_screen_close``: one of the two rules that
    # close a line at a map selection screen (this one and the one room close: they share `_fork_close`'s turn, the ceiling's
    # pricing and the second W).
    macro_ahead: int | None = None
    _screen_close = property(lambda self: self.macro_one_room or self.macro_ahead is not None)
    _map_close = property(lambda self: self.macro_fork or self._screen_close)
    _wp_on = property(lambda self: self.macro_waypoint or self.macro_fork or self._screen_close)
    # The waypoint log (module docs "The waypoint log"): off, nothing recorded; the sink of the logged rows' observation
    # tables, the tables it gets, the rows handed to it so far (the records' ``obs`` ids), and the last line set's records.
    macro_wp_log: bool = False
    macro_wp_sink = None
    _wp_names: list[str] | None = None
    _wp_obs_n: int = 0
    _macro_line_wplog: dict | None = None
    _macro_line_end: tuple[np.ndarray, np.ndarray] | None = None  # (per line: the outcome code its close ended on, the Heart killed)
    _col_heart: int | None = None  # ``ep_stats.heart_killed`` (None: a schema from before it)
    # The combat search by room (module docs "The combat search by room"): None, the one class of combat roots of before;
    # else the hard class's ``{"k", "turns", "plies"}`` (`parse_combat_hard`), the room codes that make a root hard, and the
    # hard set's output block.
    combat_hard: dict | None = None
    _hard_rooms: np.ndarray | None = None
    g_hard: int = 8
    w_at_x0: bool = True  # the macro critic is trained at fights' first decisions (module docs "The x0-free macro critic")
    floor_refund: bool = False  # the rules' floor refund (module docs "The floor refund"): off, the search of before
    forfeit_penalty = None  # the rules' forfeit penalty (module docs "The key forfeit"): None, the search of before
    key_forfeit: bool = False  # the env's key forfeit (its FORFEIT ends' closes counted): off, the search of before
    _forfeit_closed: int = 0  # the macro lines a FORFEIT end closed (per call; ``macro/closed_forfeit``)
    _rollout_rooms: np.ndarray | None = None  # the room codes a fight_end line plays out (None: every fight)
    _close_rooms: np.ndarray | None = None  # to_elite_boss: the room codes whose fight's end closes a line (module docs "The dynamic leaf")
    _macro_line_eb: np.ndarray | None = None  # to_elite_boss: per line of the last line set, closed at such a fight's end
    # K by kind and the adaptive expansion at macro roots (module docs): off, the search of before.
    macro_k_kinds: dict[str, int] | None = None
    macro_k_max: int = 0
    macro_k_c: float = 2.0
    _macro_k_of: np.ndarray | None = None  # K per decision-kind code (None: macro_k for every kind)
    # The adaptive expansion's contenders and standard error, at combat and macro roots alike (module docs "The
    # expansion's contenders and standard error"): the rule of before by default. The roots' logits on the host for them (`_root_logits`):
    # copied at a call's start when an expansion is on, else None.
    expand_rule: str = "q"
    expand_se: str = "unpaired"
    _needs_logits: bool = False
    _ml_host: tuple | None = None
    _ml_np: np.ndarray | None = None
    # The pool one chunk ahead (module docs; ``ppo.py --search-pool-ahead``): off, and no worker thread, by default.
    pool_ahead: int = 0
    _ahead_exec: ThreadPoolExecutor | None = None
    # The expert search on a slice of roots (module docs; ``ppo.py --expert-frac``): none by default, the search of before.
    expert: "Expert | None" = None
    # The last call's combat roots expanded (env indices; `_improve_gen`), the rows the expert's scores replaced (bool [N];
    # None when no expert runs) and the root actions' ``(q, legal)`` over both classes of roots (`q_legal`).
    last_combat_roots: np.ndarray | None = None
    last_expert_rows: np.ndarray | None = None
    _qlegal: tuple[torch.Tensor, torch.Tensor] | None = None
    # The staged macro search (module docs "The staged macro search"; ``macro_staged``): none by default, the search of before.
    staged: "Staged | None" = None
    # The asynchronous macro search (module docs "The asynchronous macro search"; ``ppo.py --search-macro-async``): the engine,
    # or None (the default, and a class default: the search of before, bit for bit); the combat sets' slots of the call under
    # it (released at the call's end instead of the pool's clear).
    macro_async: bool = False
    _async: "MacroAsync | None" = None
    _combat_slots: list | None = None

    def __init__(
        self,
        env,
        agent,
        tables: list[str],
        device,
        *,
        beta: float = 10.0,
        gamma: float = 1.0,
        reward: str = "combat",
        win_bonus: float = 3.0,
        progress: float = 0.3,
        act_bonus: float = 0.0,
        weights: dict[str, float] | None = None,
        det_seed: int = 0,
        pin: bool = False,
        depth: int = 1,
        top_m: int = 3,
        horizon: str = "ply",
        max_plies: int = 8,
        top_m2: int = 0,
        amp_leaf: bool = False,
        kinds: frozenset[int] | str | None = None,
        macro_k: int = 4,
        macro_max_plies: int = 56,
        macro_beta: float | None = None,
        cap_terminal: bool = False,
        refused_surrogate: bool = False,
        chunk: int | None = None,
        groups: int | None = None,
        dedup: int = 0,
        profile=None,
        heart: bool | None = None,
        free_kill_penalty: float = 0.0,
        take_free_kills: bool = False,
        take_audit: bool = False,
        turn_cost: float = 0.0,
        close_on_win: bool = False,
        chains: str = "step",
        c_w: float = 1.0,
        macro_hp_scale: float = 0.0,
        combat_k: int = 1,
        combat_k_max: int = 0,
        combat_k_c: float = 2.0,
        horizon_turns: int = 1,
        combat_exit: str = "w",
        combat_exit_const: float = DEFAULT_CONST,
        combat_exit_reset=DEFAULT_RESET,
        exit_snapshots: ExitSnapshots | None = None,
        macro_leaf: str = "combat_start",
        macro_rollout_rooms: str = "all",
        macro_ceiling: int = 400,
        macro_prior_temp: float = 1.0,
        macro_act_temp: float | None = None,
        macro_delta: float = 0.0,
        macro_fights: int = 1,
        macro_waypoint: bool = False,
        macro_waypoint_map: bool = False,
        macro_fork: bool = False,
        macro_one_room: bool = False,
        macro_ahead: int | None = None,
        macro_w_net=None,
        macro_w_net_pass: str = "wave",
        macro_world_check: bool = False,
        macro_one_world: bool = False,
        macro_wp_log: bool = False,
        macro_wp_sink=None,
        macro_wp_tables: list[str] | None = None,
        macro_wp_obs_base: int = 0,
        combat_hard=None,
        w_at_x0: bool = True,
        macro_k_kinds: dict[str, int] | str | None = None,
        macro_k_max: int = 0,
        macro_k_c: float = 2.0,
        expand_rule: str = "q",
        expand_se: str = "unpaired",
        pool_ahead: int = 0,
        expert: dict | None = None,
        floor_refund: bool = False,
        combat_charges: str = "",
        charges: CombatCharges | None = None,
        forfeit_penalty=None,
        macro_async: bool = False,
        macro_async_rows: int = 16384,
        macro_async_max_lines: int = 200_000,
        macro_one_pass: bool = False,
        macro_staged: dict | None = None,
        combat_v_net=None,
        combat_w_net=None,
        combat_rerolls: int | None = None,
        combat_exit_w_net=None,
        combat_exit_w_scale: float | None = None,
        v_rows: str = "all",
        w_rows: str = "all",
        cpu_featurizer: bool = False,
        combat_transposition: bool = False,
        combat_hard_staged: dict | str | None = None,
    ):
        # The settings as given (every keyword; the expert search and the staged search's later stages are built from them:
        # `Expert`, `Staged`).
        self.settings = {k: v for k, v in locals().items() if k not in ("self", "env", "agent", "tables", "device")}
        # The staged macro search (module docs "The staged macro search"): its settings, and what it is not built beside.
        staged = parse_staged(macro_staged)
        if staged is not None:
            if macro_leaf != "fight_end" or macro_rollout_rooms != "all":
                raise ValueError("macro_staged: its screen and its confirmation close their lines at a map selection screen M "
                                 f"floors ahead (macro_ahead's close): it needs macro_leaf='fight_end' and macro_rollout_rooms="
                                 f"'all', not {macro_leaf!r} and {macro_rollout_rooms!r}")
            if macro_async:
                raise ValueError("macro_staged is built in the lockstep search alone (the search play time runs): macro_async, the "
                                 "trainer's engine, is refused beside it")
            if expert is not None and float(expert.get("frac") or 0.0) != 0.0:
                raise ValueError("macro_staged is not built beside the expert search (expert): two searches would replace the same "
                                 "roots' rows")
            if macro_delta != 0.0:
                raise ValueError(f"macro_staged: the stages' rules read the raw q (the gap, the leaders' order, the scores): the "
                                 f"macro cutoff (macro_delta {macro_delta}) is refused beside it")
            if macro_act_temp is not None and macro_act_temp != macro_prior_temp:
                raise ValueError(f"macro_staged acts by its own rule (greedy unless a switch is confirmed): an acting temperature "
                                 f"other than the prior's (macro_act_temp {macro_act_temp}, macro_prior_temp {macro_prior_temp}) "
                                 "is refused beside it")
        if depth not in (1, 2):
            raise ValueError(f"depth must be 1 or 2, not {depth}")
        if combat_k < 1:
            raise ValueError(f"combat_k (determinizations per combat root) must be at least 1, not {combat_k}")
        if combat_k_max < 0 or (combat_k_max and combat_k_max <= combat_k):
            raise ValueError(f"combat_k_max (the adaptive expansion's worlds) must be 0 (off) or above combat_k {combat_k}, not {combat_k_max}")
        if combat_k_max and combat_k < 2:
            raise ValueError(f"combat_k_max {combat_k_max} (the adaptive expansion) needs combat_k >= 2 (the across-world deviation), not {combat_k}")
        if not combat_k_c > 0:
            raise ValueError(f"combat_k_c (the expansion's standard errors) must be positive, not {combat_k_c}")
        if combat_k > 1 and depth == 2:
            raise ValueError(f"combat_k {combat_k} (K worlds at combat roots) has no second ply: depth must be 1, not {depth}")
        if chains not in CHAINS:
            raise ValueError(f"chains must be step or semi, not {chains!r}")
        if not macro_hp_scale >= 0:
            raise ValueError(f"macro_hp_scale divides the macro reward's HP change: need it >= 0 (0: no HP term), not {macro_hp_scale}")
        if macro_hp_scale and chains != "semi":
            raise ValueError(f"macro_hp_scale {macro_hp_scale} shapes the macro lines' reward: it needs chains='semi'")
        if horizon not in ("ply", "turn"):
            raise ValueError(f"horizon must be ply or turn, not {horizon!r}")
        if int(horizon_turns) != horizon_turns or horizon_turns < 1:
            raise ValueError(f"horizon_turns (the turns a combat line plays) must be an integer >= 1, not {horizon_turns}")
        if horizon_turns > 1 and horizon != "turn":
            raise ValueError(f"horizon_turns {horizon_turns} closes the turn horizon's lines N turns ahead: it needs horizon='turn', "
                             f"not {horizon!r} (the ply horizon has no turns)")
        if horizon_turns > 1 and depth == 2:
            raise ValueError(f"horizon_turns {horizon_turns} has no second ply (the second ply runs under the ply horizon): depth "
                             f"must be 1, not {depth}")
        if top_m2 < 0:
            raise ValueError(f"top_m2 must be 0 (every legal action) or positive, not {top_m2}")
        if macro_k < 1:
            raise ValueError(f"macro_k (determinizations per out-of-combat root) must be at least 1, not {macro_k}")
        if macro_max_plies < 0:
            raise ValueError(f"macro_max_plies must be 0 or positive, not {macro_max_plies}")
        # K by kind and the adaptive expansion at macro roots (module docs).
        k_kinds = parse_macro_k_kinds(macro_k_kinds)
        if int(macro_k_max) != macro_k_max or macro_k_max < 0 or (macro_k_max and macro_k_max <= macro_k):
            raise ValueError(f"macro_k_max (the macro roots' adaptive expansion's worlds) must be 0 (off) or above macro_k {macro_k}, "
                             f"not {macro_k_max}")
        if macro_k_max and (macro_k < 2 or any(k < 2 for k in (k_kinds or {}).values())):
            raise ValueError(f"macro_k_max {macro_k_max} (the adaptive expansion) needs every macro root's K >= 2 (the across-world "
                             f"deviation): macro_k {macro_k}, macro_k_kinds {format_macro_k_kinds(k_kinds)}")
        if not (math.isfinite(macro_k_c) and macro_k_c >= 0):
            raise ValueError(f"macro_k_c (the macro expansion's standard errors) must be finite and >= 0 (0: never), not {macro_k_c}")
        # The expansion's contenders and standard error (module docs of the same name), at both classes of root.
        if expand_rule not in EXPAND_RULES:
            raise ValueError(f"expand_rule (the expansion's contenders) must be one of {EXPAND_RULES}, not {expand_rule!r}")
        if expand_se not in EXPAND_SES:
            raise ValueError(f"expand_se (the expansion's standard error) must be one of {EXPAND_SES}, not {expand_se!r}")
        m_beta = beta if macro_beta is None else macro_beta
        if expand_rule != "q" and ((combat_k_max and not beta > 0) or (macro_k_max and not m_beta > 0)):
            raise ValueError(f"expand_rule {expand_rule!r} ranks the options by q_bar + l / beta: it needs beta > 0 at the roots "
                             f"it expands, not beta {beta} (combat_k_max {combat_k_max}), macro_beta {m_beta} (macro_k_max {macro_k_max})")
        # The macro lines' rollout leaf, ply ceiling and prior temperature (module docs).
        if macro_leaf not in MACRO_LEAVES:
            raise ValueError(f"macro_leaf must be one of {MACRO_LEAVES}, not {macro_leaf!r}")
        if macro_rollout_rooms not in ROLLOUT_ROOMS:
            raise ValueError(f"macro_rollout_rooms must be one of {tuple(ROLLOUT_ROOMS)}, not {macro_rollout_rooms!r}")
        if macro_rollout_rooms != "all" and macro_leaf != "fight_end":
            what = ("closes a line after its first ELITE or BOSS fight or its N-th fight" if macro_rollout_rooms in CLOSE_ROOMS
                    else "names the fights a line plays out")
            raise ValueError(f"macro_rollout_rooms {macro_rollout_rooms!r} {what}: it needs macro_leaf='fight_end', not {macro_leaf!r}")
        if int(macro_ceiling) != macro_ceiling or macro_ceiling < 1 or macro_ceiling < macro_max_plies + 1:
            raise ValueError(f"macro_ceiling (a macro line's total plies, the root option included) must be an integer of at least "
                             f"macro_max_plies + 1 = {macro_max_plies + 1}, not {macro_ceiling}")
        if not (math.isfinite(macro_prior_temp) and macro_prior_temp > 0):
            raise ValueError(f"macro_prior_temp (T in l / T + beta * q) must be positive, not {macro_prior_temp}")
        if macro_act_temp is not None and not (math.isfinite(macro_act_temp) and macro_act_temp > 0):
            raise ValueError(f"macro_act_temp (T_act in the acting score l / T_act + beta * q) must be finite and positive, or None "
                             f"(the action chosen by the target score), not {macro_act_temp}")
        # The macro cutoff (module docs "The macro cutoff (delta)"): 0 is the raw q, the search of before bit for bit.
        if not (math.isfinite(macro_delta) and macro_delta >= 0):
            raise ValueError(f"macro_delta (the macro cutoff: the score reads q_max at every option within delta of the best, in q "
                             f"units) must be finite and >= 0 (0: the raw q), not {macro_delta}")
        # The N-fight rollout leaf (module docs): N 1 is the fight_end leaf of before; N >= 2 plays N fights over every room.
        if int(macro_fights) != macro_fights or macro_fights < 1:
            raise ValueError(f"macro_fights (the fights a macro line plays before it closes) must be an integer >= 1, not {macro_fights}")
        if macro_fights > 1 and macro_leaf != "fight_end":
            raise ValueError(f"macro_fights {macro_fights} plays the fights out: it needs macro_leaf='fight_end', not {macro_leaf!r}")
        if macro_fights > 1 and ROLLOUT_ROOMS[macro_rollout_rooms] is not None:
            raise ValueError(f"macro_fights {macro_fights} counts every fight a line plays: it needs macro_rollout_rooms='all' or "
                             f"'to_elite_boss', not {macro_rollout_rooms!r} (whose other fights close a line at their start)")
        # The waypoint close (module docs "The waypoint close"): a fight_end line's close moved to the next MAP node.
        if macro_waypoint and macro_leaf != "fight_end":
            raise ValueError(f"macro_waypoint runs a line past its fight's end to the next MAP node: it needs macro_leaf='fight_end', "
                             f"not {macro_leaf!r}")
        if macro_waypoint and ROLLOUT_ROOMS[macro_rollout_rooms] is not None:
            raise ValueError(f"macro_waypoint closes a line at a MAP node, but macro_rollout_rooms {macro_rollout_rooms!r} closes a line "
                             f"entering a hallway fight at its first decision (no waypoint): use 'all' or 'to_elite_boss'")
        # The fork close (module docs "The fork close"): a fight_end line closes at a MAP fork after its N-th fight or at a new
        # act's first map choice; the dynamic leaf's elite/boss close and the waypoint close are the rules it replaces.
        if macro_fork and macro_leaf != "fight_end":
            raise ValueError(f"macro_fork runs a line through its fights to a MAP fork: it needs macro_leaf='fight_end', not {macro_leaf!r}")
        if macro_fork and macro_rollout_rooms != "all":
            raise ValueError(f"macro_fork closes a line at a MAP fork after its N-th fight or at a new act's first map choice, never at "
                             f"an ELITE or a BOSS fight's end: it replaces macro_rollout_rooms {macro_rollout_rooms!r}; use 'all'")
        if macro_fork and macro_waypoint:
            raise ValueError("macro_fork and macro_waypoint are two close rules for a fight_end line (a MAP fork after N fights, the "
                             "first MAP node after the N-th fight): give one")
        # The one room close (module docs "The one room close"): a fight_end line closes at the first map selection screen it stands at
        # after its root's step; the dynamic leaf's close, the waypoint close and the fork close are the rules it replaces.
        if macro_one_room and macro_leaf != "fight_end":
            raise ValueError(f"macro_one_room plays a line's room out (its fight too) to the next MAP decision: it needs "
                             f"macro_leaf='fight_end', not {macro_leaf!r}")
        if macro_one_room and macro_rollout_rooms != "all":
            raise ValueError(f"macro_one_room closes a line at the first map selection screen after its root's step, never at a fight's start "
                             f"or end: it replaces macro_rollout_rooms {macro_rollout_rooms!r}; use 'all'")
        if macro_one_room and (macro_waypoint or macro_fork):
            raise ValueError(f"macro_one_room and {'macro_waypoint' if macro_waypoint else 'macro_fork'} are two close rules for a "
                             "fight_end line (the first MAP node after the root's step; "
                             f"{'the first MAP node after the N-th fight' if macro_waypoint else 'a MAP fork after N fights'}): give one")
        # The floors ahead close (module docs "The floors ahead close"): a fight_end line closes at the first map selection screen
        # whose floor is at least its root's + M; the one room close, the waypoint close and the fork close are other rules.
        if macro_ahead is not None:
            whole = (isinstance(macro_ahead, (int, np.integer)) and not isinstance(macro_ahead, bool)) \
                or (isinstance(macro_ahead, float) and macro_ahead.is_integer())  # (a string, a list, a NaN: refused here by name)
            if not whole or macro_ahead < 1:
                raise ValueError(f"macro_ahead (the floors ahead a macro line closes at: the first map selection screen whose floor is "
                                 f"at least the root's + M) must be an integer >= 1 or None, not {macro_ahead!r}")
            if macro_leaf != "fight_end":
                raise ValueError(f"macro_ahead plays a line's floors out (their fights too) to a map selection screen: it needs "
                                 f"macro_leaf='fight_end', not {macro_leaf!r}")
            if macro_rollout_rooms != "all":
                raise ValueError(f"macro_ahead closes a line at a map selection screen M floors ahead, never at a fight's start or end: "
                                 f"it replaces macro_rollout_rooms {macro_rollout_rooms!r}; use 'all'")
            other = "macro_one_room" if macro_one_room else "macro_waypoint" if macro_waypoint else "macro_fork" if macro_fork else None
            if other is not None:
                raise ValueError(f"macro_ahead and {other} are two close rules for a fight_end line: give one")
            if macro_async:
                raise ValueError("macro_ahead is built in the lockstep search alone (the search play time and the labeller run): "
                                 "macro_async, the trainer's engine, is refused beside it")
            if macro_one_world:
                raise ValueError("macro_ahead and macro_one_world: one world for world-independent lines is built on the one room "
                                 "close alone (its joins and its line table read the one room close's armed lines; a +M line "
                                 "always enters a new room before its close, which reads its world, so the rule would free no "
                                 "option): "
                                 "macro_one_world is refused beside macro_ahead")
        # The second W at the one room close (module docs of that name): a win-logit network values the one room closes and q
        # is a win probability; the combinations whose values would not be probabilities are refused by name.
        if macro_w_net_pass not in W_NET_PASSES:
            raise ValueError(f"macro_w_net_pass (the second W's passes) is one of {W_NET_PASSES}, not {macro_w_net_pass!r}")
        if macro_w_net_pass != "wave" and macro_w_net is None:
            raise ValueError(f"macro_w_net_pass {macro_w_net_pass!r} sets the passes of the second W: it needs macro_w_net")
        if macro_w_net is not None:
            if not (isinstance(macro_w_net, (str, os.PathLike)) or callable(macro_w_net)):
                raise ValueError(f"macro_w_net (the second W: a win-logit network valuing the one room closes) must be a module "
                                 f"net(obs) -> logits [B], or a W fit's checkpoint path, not {macro_w_net!r}")
            if not (macro_one_room or macro_ahead is not None):
                raise ValueError("macro_w_net (a second network as W, its output a win logit) values a macro line at its one room "
                                 "close alone: it needs macro_one_room (or macro_ahead, the same close M floors ahead)")
            if macro_k_max:
                raise ValueError(f"macro_w_net makes the macro q a win probability, and the adaptive expansion's rule (macro_k_max "
                                 f"{macro_k_max}, macro_k_c: margins in the macro reward's units over every world) is not built for "
                                 "it (a world may be left out of an option's mean): use a fixed K (macro_k_max 0)")
            if macro_async:
                raise ValueError("macro_w_net is built in the lockstep search alone (the search play time and the labeller run): "
                                 "macro_async, the trainer's engine, is refused beside it")
            if expert is not None and float(expert.get("frac") or 0.0) != 0.0:
                raise ValueError("macro_w_net is not built beside the expert search (expert): its second Lookahead would mix the "
                                 "two units at one root")
        if macro_waypoint_map and not (macro_waypoint or macro_fork or macro_one_room or macro_ahead is not None):
            raise ValueError("macro_waypoint_map values a line the ceiling cuts at the last MAP node it passed, a record of the waypoint "
                             "close (or the fork close): it needs macro_waypoint (or macro_fork; macro_one_room and macro_ahead take "
                             "it and read nothing of it)")
        # The waypoint log (module docs "The waypoint log"): the MAP nodes a line passes are tracked under those rules alone.
        if macro_wp_log and not (macro_waypoint or macro_fork or macro_one_room or macro_ahead is not None):
            raise ValueError("macro_wp_log records the MAP decisions a macro line passes or closes at: it needs a close rule that "
                             "tracks them (macro_waypoint, macro_fork, macro_one_room or macro_ahead)")
        if macro_wp_sink is not None and not callable(macro_wp_sink):
            raise ValueError(f"macro_wp_sink (the waypoint log's rows' observation tables) must be a callable sink(tables, meta) or "
                             f"None, not {macro_wp_sink!r}")
        if (macro_wp_sink is not None or macro_wp_tables is not None or macro_wp_obs_base) and not macro_wp_log:
            raise ValueError("macro_wp_sink, macro_wp_tables and macro_wp_obs_base are the waypoint log's (the observation tables of "
                             "its rows and their ids): they need macro_wp_log")
        if int(macro_wp_obs_base) != macro_wp_obs_base or macro_wp_obs_base < 0:
            raise ValueError(f"macro_wp_obs_base (the first id of the rows handed to the waypoint log's sink) must be an integer >= 0, "
                             f"not {macro_wp_obs_base}")
        # The combat search by room (module docs "The combat search by room"): the hard class's own K, turns and ply bound.
        hard = parse_combat_hard(combat_hard)
        if hard is not None and horizon != "turn":
            raise ValueError(f"combat_hard gives the hard combat roots their own turns and ply bound: it needs horizon='turn', not {horizon!r}")
        if hard is not None and depth != 1:
            raise ValueError(f"combat_hard has no second ply (its lines run under the turn horizon): depth must be 1, not {depth}")
        if hard is not None and hard["c"] is None:  # the hard class's expansion threshold: the search's unless the spec gives one
            hard["c"] = float(combat_k_c)
        if hard is not None and hard["k_max"] and expand_rule != "q" and not beta > 0:
            raise ValueError(f"expand_rule {expand_rule!r} ranks the options by q_bar + l / beta: it needs beta > 0 at the roots it expands, "
                             f"not beta {beta} (combat_hard k_max {hard['k_max']})")
        if not w_at_x0 and chains != "semi":
            raise ValueError(f"w_at_x0=False describes the two chains' macro critic (trained at the macro decisions alone): it needs "
                             f"chains='semi', not {chains!r}")
        if macro_leaf == "fight_end" and chains == "semi" and getattr(getattr(agent, "_orig_mod", agent), "stacks", "one") == "two":
            raise ValueError("macro_leaf='fight_end' plays a fight with the macro pass's logits (stack='macro'), which under "
                             "stacks='two' are the macro stack's, not the policy's: use stacks='shared'")
        if dedup not in (0, 1, 2):
            raise ValueError(f"dedup must be 0 (off), 1 (out-of-combat waves) or 2 (every wave), not {dedup}")
        if pool_ahead not in (0, 1):
            raise ValueError(f"pool_ahead must be 0 (off) or 1 (the next chunk's pool call during a chunk's launch), not {pool_ahead}")
        # The pool one chunk ahead (module docs "The pool one chunk ahead"; speed only: the same rows and passes).
        self.pool_ahead = int(pool_ahead)
        self._ahead_exec = None
        self.top_m2, self.amp_leaf = int(top_m2), bool(amp_leaf)
        self.horizon, self.max_plies = horizon, int(max_plies)
        # The turn horizon's lines close N turns ahead (module docs "The combat horizon of N turns").
        self.horizon_turns = int(horizon_turns)
        self.env, self.agent, self.device = env, agent, device
        self.beta, self.gamma = float(beta), float(gamma)
        self.depth, self.top_m = int(depth), int(top_m)
        self.schema = env.schema()
        self.n = env.num_envs
        # The forced rows (module docs "The forced rows"): under the env's afterstate nodes the out-of-combat rows with at
        # most one legal action beyond the potion verbs are never roots. Read from the env's config as the env reads it
        # (`rewards.afterstate_nodes`: an act or run config without the key plays the env's default, on since 2026-11-01), so
        # eval, the dumps and the trainer agree with the env they run; False under ``false`` (the search of before, bit for bit).
        self.forced_rows = afterstate_nodes(getattr(env, "config", None))
        self._potion_verbs = np.zeros(layout.ACTION_COUNT, dtype=bool)
        self._potion_verbs[layout.USE_POTION_BASE : layout.DISCARD_POTION_BASE + layout.MAX_POTIONS] = True
        self._counted = np.flatnonzero(~self._potion_verbs).astype(np.int32)  # the actions the forced rule counts (`_forced_children`)
        self.last_forced: np.ndarray | None = None
        self.heart = plays_final_act(getattr(env, "config", None)) if heart is None else bool(heart)
        # The env's key forfeit (module docs "The key forfeit"): the macro lines its FORFEIT ends close, counted (only then).
        self.key_forfeit = key_forfeit_on(getattr(env, "config", None))
        # The floor refund (module docs "The floor refund"): the rules' own, so a line that ends lost pays it where the trainer's
        # chain does: the macro lines' rule always, this one (the combat waves', every wave under "step") as V's chain.
        self.floor_refund = bool(floor_refund)
        # The forfeit penalty (module docs "The key forfeit"): the rules' own too, where the trainer's chains pay it: the macro
        # lines' rule under "semi", this one (every wave) under "step"; never a combat wave's under "semi" (V's chain).
        self.forfeit_penalty = parse_forfeit_penalty(forfeit_penalty)
        if self.forfeit_penalty is not None:
            why = milestone_exit_refusal(chains, combat_exit, "the forfeit penalty of the forfeits ahead")
            if why:
                raise ValueError(f"the forfeit penalty {why}")
        # The HP term's scale (`rewards`' module docs "The HP scale per class"): the env's class's starting max HP, read from
        # its config as ``heart`` is, so the lines price HP as the trainer's chains do (80, the rules' default, for the Ironclad).
        self.hp_scale = hp_scale_of(getattr(env, "config", None))
        self.rule = make_rule(self.schema, reward, win_bonus, progress, act_bonus, self.heart,
                              floor_refund=combat_refund(self.floor_refund, chains, combat_exit),
                              forfeit_penalty=self.forfeit_penalty if chains != "semi" else None, hp_scale=self.hp_scale)
        self.w = weights_array(self.schema, weights)
        # The annealed elite bonus (module docs "The annealed elite bonus"): the trainer's b of the update (`set_elite_bonus`;
        # 0: none, the search of before), paid where the trainer's chains pay it; the wave rows that paid it (per call).
        self.elite_bonus, self._elite_paid = 0.0, 0
        self.col_elite, self.col_act = self.schema.col("events", "elite_won"), self.schema.col("scalars", "act")
        # The annealed hallway potion tax (module docs "The annealed hallway potion tax"): the trainer's t of the update and its
        # tracker of the hallway fights (`set_potion_tax`; t 0: none, the search of before), paid where the trainer's chains
        # pay it; the line steps that paid it (per call).
        self.potion_tax, self.tax_fights, self._tax_paid = 0.0, None, 0
        # The annealed key and boss bonuses (module docs "The annealed key and boss bonuses"): the trainer's triples of the
        # update (`set_key_bonus`, `set_boss_bonus`; zeros: none, the search of before), paid where the trainer's chains pay
        # them; the line steps that paid them (per call).
        self.key_bonus, self.boss_bonus, self._key_paid, self._boss_paid = None, None, 0, 0
        self.col_keys = [self.schema.col("scalars", c) for c in KEY_COLUMNS]
        self.col_boss, self.col_act_delta = self.schema.col("events", "boss_won"), self.schema.col("events", "act_delta")
        self.room_hallway = self.schema.code("room_symbol", POTION_TAX_ROOM)
        # The two chains (module docs): the macro lines' reward rule (the run reward without its HP
        # term, or with the shaping term (healed - lost) / macro_hp_scale) and their leaf stack, the
        # combat lines' weight on a leaf that left combat.
        self.chains, self.c_w, self.macro_hp_scale = chains, float(c_w), float(macro_hp_scale)
        self.macro_rule = None
        if chains == "semi":
            mod = getattr(agent, "_orig_mod", agent)
            if getattr(mod, "stacks", "one") == "one":
                raise ValueError("chains='semi' prices the macro lines' leaves with the macro stack (stack='macro'): the agent has one stack")
            self.macro_rule = make_rule(self.schema, reward, win_bonus, progress, act_bonus, self.heart, hp_term=self.macro_hp_scale,
                                        floor_refund=self.floor_refund, forfeit_penalty=self.forfeit_penalty, hp_scale=self.hp_scale)
        # The combat exit term (module docs "The combat exit term"; `combat_exit`): under const_diff a
        # combat line's leaf that left its fight alive is valued C + W(y') - W(y°), y° from the leaf's
        # row and its root's pre-fight snapshot (`exit_snap`: the driver's tracker, or one of its own
        # that the driver updates through `observe`).
        items = check_exit(combat_exit, float(combat_exit_const), combat_exit_reset, chains, self.c_w)
        self.combat_exit, self.exit_const, self.exit_reset = combat_exit, float(combat_exit_const), items
        self.exit_snap = None
        self.exit_c = combat_exit == "const"  # the constant alone (module docs): a leaf that left its fight is valued C, no pass
        # V at the turn starts only (module docs of that name; ``ppo.py --v-rows turn_start``): the combat lines read V at turn
        # starts alone, so a line open at its ply bound plays on to the turn boundary (`_to_boundary_gen`).
        if v_rows not in ("all", "turn_start"):
            raise ValueError(f"v_rows must be 'all' or 'turn_start', not {v_rows!r}")
        if v_rows == "turn_start" and (horizon != "turn" or int(depth) != 1):
            raise ValueError(f"v_rows 'turn_start' (V trained at the turn starts alone) needs the combat lines to close at a turn "
                             f"start: horizon='turn' and depth 1, not horizon {horizon!r} at depth {depth} (V read at every child)")
        self.v_turn_start = v_rows == "turn_start"
        self._bound_stats: dict[str, float] = {}
        # W at the map selection screens only (module docs of that name; ``ppo.py --w-rows map``): a guard and nothing else:
        # the macro lines must close on W's rows (the one room close, or the floors ahead close: the same screens).
        if w_rows not in ("all", "map"):
            raise ValueError(f"w_rows must be 'all' or 'map', not {w_rows!r}")
        if w_rows == "map" and names_macro_kind(kinds) and not (macro_one_room or macro_ahead is not None):
            raise ValueError("w_rows 'map' (W trained at the map selection screens alone) needs the macro lines to close at a map "
                             "selection screen: macro_one_room (or macro_ahead), not the fight's start or end, a MAP Proceed row "
                             "or y' (W read where it has no target)")
        if combat_exit == "const_diff":
            if exit_snapshots is not None and (exit_snapshots.items != items or exit_snapshots.n != self.n):
                raise ValueError(f"exit_snapshots resets {exit_snapshots.items} over {exit_snapshots.n} envs, not {items} over {self.n}")
            # The env's reward-potion rule (`combat_exit`'s potions item): y° takes a line's exit step's claims.
            auto = auto_claims_potions(getattr(env, "config", None)) and "potions" in items
            if exit_snapshots is not None and exit_snapshots.auto_potions != auto:
                raise ValueError(f"exit_snapshots' auto_potions {exit_snapshots.auto_potions}, but the env's reward-potion rule "
                                 f"(\"auto_claim_potions\") is {'on' if auto else 'off'}")
            # The env's discard rule (`combat_exit`'s potions item): y°'s DISCARD bits recomputed by it.
            drule = discard_only_for_waiting_potion(getattr(env, "config", None)) and "potions" in items
            if exit_snapshots is not None and exit_snapshots.discard_rule != drule:
                raise ValueError(f"exit_snapshots' discard_rule {exit_snapshots.discard_rule}, but the env's discard rule "
                                 f"(\"discard_only_for_waiting_potion\") is {'on' if drule else 'off'}")
            self.exit_snap = exit_snapshots if exit_snapshots is not None else ExitSnapshots(self.schema, self.n, items, macro_kinds=MACRO_KINDS,
                                                                                             auto_potions=auto, discard_rule=drule)
        self._exit_stats: dict[str, float] = {}
        # The separate W in the combat exit term (module docs of that name; ``combat_exit_w_net``): the exit term's and the
        # charges' W differences through a separate win-logit network times the user's multiplier (`wnet.ScaledW`), the
        # policy's own W head not run for them. None (the default): nothing below is read, the search of before bit for bit.
        self.exit_w, self._xw_names = None, None
        if combat_exit_w_net is None:
            if combat_exit_w_scale is not None:
                raise ValueError(f"combat_exit_w_scale {combat_exit_w_scale!r} (the multiplier of the separate W's win "
                                 "probabilities in the combat exit term) needs combat_exit_w_net (the separate W network)")
        else:
            self._exit_w_setup(combat_exit_w_net, combat_exit_w_scale, combat_exit, combat_v_net, kinds, macro_w_net, env, tables)
        # The combat charges (module docs "The combat charges"; `combat_charges`): a combat line's step that changes its
        # charged state (potions, gold, max HP) pays the table's prices of its root's fight (a hallway's alone), a step that
        # ends the fight minus the potential (the trainer's rule), from the driver's tracker (``charges``: the trainer's) or
        # one of its own that the driver updates through `observe` (`search_policy` does).
        citems = check_charges(combat_charges, chains, combat_exit, items)
        self.combat_charges = ",".join(citems)
        self.charges = None
        if citems:
            if charges is not None and (charges.items != citems or charges.n != self.n):
                raise ValueError(f"charges charges {charges.items} over {charges.n} envs, not {citems} over {self.n}")
            # The gold's events (schema 1.24) are written only under the env's gold_escrow: the lines read them too.
            check_charges_env(citems, getattr(env, "config", None), "the env's config")
            drule = discard_only_for_waiting_potion(getattr(env, "config", None))  # (x0's edit under the env's discard rule)
            if charges is not None and charges.discard_rule != drule:
                raise ValueError(f"charges' discard_rule {charges.discard_rule}, but the env's discard rule "
                                 f"(\"discard_only_for_waiting_potion\") is {'on' if drule else 'off'}")
            if charges is not None:  # (a driver's tracker prices with the W this search's exits read: the same separate W, or none)
                from .wnet import ScaledW

                theirs, ours = getattr(charges, "w_fn", None), self.exit_w
                same = (isinstance(theirs, ScaledW) and theirs.net is ours.net and theirs.scale == ours.scale) if ours is not None \
                    else not isinstance(theirs, ScaledW)
                if not same:
                    mine = repr(ours) if ours is not None else "the policy's own W (no combat_exit_w_net)"
                    raise ValueError(f"charges (the driver's tracker) prices the charges with {theirs!r}, but this search's exit term "
                                     f"reads {mine}: the exits and the charges price with one W (module docs \"The separate W in "
                                     "the combat exit term\")")
            if self.exit_w is None:
                names_c, w_fn = list(tables) + ["mask", "scalars"], (lambda o: agent(o, stack="macro")[1])
            else:  # (x0 kept for every table the separate W reads too)
                names_c, w_fn = list(dict.fromkeys(list(tables) + ["mask", "scalars"] + self._xw_names)), self.exit_w
            self.charges = charges if charges is not None else CombatCharges(
                self.schema, self.n, citems, names=names_c, w_fn=w_fn,
                table=True, device=device, macro_kinds=MACRO_KINDS, discard_rule=drule)
            self.col_pid = self.schema.col("potions", "potion_id")
            self.col_max_hp = self.schema.col("scalars", "max_hp")
            self.col_gold_ev = tuple(self.schema.col("events", c) for c in ("escrow_lost", "room_gold_x100", "combat_gold_gained"))
        elif charges is not None:
            raise ValueError("charges (a combat charges' tracker) given without combat_charges")
        self._charge_stats: dict[str, float] = {}
        # The free-kill penalty at the roots (``ppo.py --free-kill-penalty``; module docs): P, and
        # the export's first column in the ring's scalars (the env's own observation of the root).
        if free_kill_penalty < 0:
            raise ValueError(f"free_kill_penalty is a penalty's size: need it >= 0, not {free_kill_penalty}")
        self.fk_penalty = float(free_kill_penalty)
        # The lines take free kills (``ppo.py --search-take-free-kills``; module docs), probing
        # their COMBAT_TURN nodes on the pool (``take_audit``: the full detector at every such node,
        # for the prefilter's blind spot; tests and measurements).
        self.take_kills, self.take_audit = bool(take_free_kills), bool(take_audit)
        # The combat turn cost (``ppo.py --combat-turn-cost``; module docs): -epsilon per player turn
        # a line's step passes in combat, as the trainer charges it.
        if turn_cost < 0:
            raise ValueError(f"turn_cost is a cost's size: need it >= 0, not {turn_cost}")
        self.turn_cost = float(turn_cost)
        self._turns_charged = 0
        # The turn horizon's lines close where their combat is won (``ppo.py --search-close-on-win``;
        # module docs): ``_closed_win`` marks such lines per call (root, action), for diagnostics.
        self.close_on_win = bool(close_on_win)
        self._closed_win: np.ndarray | None = None
        if self.take_kills and self.horizon != "turn":
            raise ValueError(f"take_free_kills needs the turn horizon (its lines' in-line plies), not {self.horizon!r}")
        self.turn_code = self.schema.code("decision_kind", "COMBAT_TURN")
        self.col_won = self.schema.col("events", "combat_won")
        self._take_stats: dict[str, float] = {}
        self._took: np.ndarray | None = None
        self.col_fk = None
        if self.fk_penalty > 0:
            names_sc = [c.name for c in self.schema["scalars"].columns]
            if not all(c in names_sc for c in FREE_KILL_COLUMNS) or not free_kill_on(getattr(env, "config", None)):
                raise ValueError('free_kill_penalty needs the env\'s free-kill export ("sts": {"free_kill": true}, schema 1.17)')
            self.col_fk = self.schema.col("scalars", FREE_KILL_COLUMNS[0])
            if [self.schema.col("scalars", c) for c in FREE_KILL_COLUMNS] != list(range(self.col_fk, self.col_fk + len(FREE_KILL_COLUMNS))):
                raise ValueError("the free-kill export's columns are not contiguous")
        self.tables = list(tables)
        self.names = list(dict.fromkeys(list(tables) + ["mask"] + (["monsters"] if self.rule else [])))
        self.col_turn = self.schema.col("scalars", "turn")
        self.col_kind = self.schema.col("scalars", "decision_kind")
        self.terminal_code = self.schema.code("decision_kind", "TERMINAL")
        names = self.schema.enums["decision_kind"]
        if isinstance(kinds, str):
            kinds = parse_kinds(kinds, self.schema)
        # Match and Keep is never searched (module docs "The decision-kind mask"): None is every kind but MATCH_GAME, and a
        # set of codes given directly (not through `parse_kinds`, which never names it) loses its code, so no path roots it.
        kinds = searchable(range(len(names)) if kinds is None else kinds, names)
        self.kinds = np.asarray(sorted(kinds), dtype=np.int64)
        # The out-of-combat kinds searched get the combat-start horizon (module docs; this replaces
        # review finding N1's refusal of them under the turn horizon); None: no macro search at all.
        macro = sorted(kinds & {names.index(k) for k in MACRO_KINDS if k in names})
        self.macro_kinds = np.asarray(macro, dtype=np.int64) if macro else None
        self.combat_codes = np.asarray([names.index(k) for k in COMBAT_KINDS if k in names], dtype=np.int64)
        if self.charges is not None and not self.charges.table and set(self.combat_codes.tolist()) & kinds:
            raise ValueError("charges (the driver's combat charges' tracker) has no price table, which this search's combat lines read: "
                             "build it with table=True")
        self.deck_select = names.index("DECK_SELECT") if "DECK_SELECT" in names else -1
        self.kind_names = list(names)
        self.macro_k, self.macro_max_plies = int(macro_k), int(macro_max_plies)
        self.macro_beta = self.beta if macro_beta is None else float(macro_beta)
        # K by kind and the adaptive expansion at macro roots (module docs): K per decision-kind code (None when no kind is
        # listed: every root at macro_k, the search of before), M and c.
        self.macro_k_kinds = k_kinds
        self._macro_k_of = None
        if k_kinds:
            self._macro_k_of = np.full(len(names), self.macro_k, dtype=np.int64)
            for name, k in k_kinds.items():
                if name in names:
                    self._macro_k_of[names.index(name)] = k
        self.macro_k_max, self.macro_k_c = int(macro_k_max), float(macro_k_c)
        # The macro lines' rollout leaf, ply ceiling and prior temperature (module docs "The rollout leaf, the
        # ply accounting and the prior temperature"): under elite_boss the room codes whose fights a line plays
        # out (`scalars.room_kind`, the schema's room_symbol vocabulary), the others closing at their start.
        self.macro_leaf, self.macro_rollout_rooms = str(macro_leaf), str(macro_rollout_rooms)
        self.macro_ceiling, self.macro_prior_temp = int(macro_ceiling), float(macro_prior_temp)
        self.macro_act_temp = None if macro_act_temp is None else float(macro_act_temp)
        self.last_act_score = None  # the last call's acting score (`improve`)
        self.macro_delta = float(macro_delta)  # the macro cutoff (module docs "The macro cutoff (delta)"): 0.0, the raw q
        self.macro_fights = int(macro_fights)
        # The waypoint close (module docs "The waypoint close"): the MAP node is a row only under the env's afterstate nodes
        # (`forced_rows`: without them a single-legal map screen is auto-applied and the line would never stand at it), so the
        # switch is refused where an out-of-combat kind is searched without them (a combat-only search runs no macro line).
        self.macro_waypoint = bool(macro_waypoint)
        self.macro_waypoint_map = bool(macro_waypoint_map)
        if self.macro_waypoint and self.macro_kinds is not None and not self.forced_rows:
            raise ValueError("macro_waypoint closes a macro line at the next MAP decision, a row only under the env's afterstate "
                             "nodes (\"sts\": {\"afterstate_nodes\": true}, the env's default for act and run episodes since "
                             "2026-11-01): the env config turns them off")
        names_k = self.schema.enums["decision_kind"]
        self._map_code = names_k.index("MAP") if "MAP" in names_k else -1
        self._reward_code = names_k.index("COMBAT_REWARD") if "COMBAT_REWARD" in names_k else -1
        self._macro_line_wp = None
        # The fork close (module docs "The fork close"): the MAP node a row under the afterstate nodes alone, as the waypoint close.
        self.macro_fork = bool(macro_fork)
        if self.macro_fork and self.macro_kinds is not None and not self.forced_rows:
            raise ValueError("macro_fork closes a macro line at a MAP fork, a row only under the env's afterstate nodes (\"sts\": "
                             "{\"afterstate_nodes\": true}, the env's default for act and run episodes since 2026-11-01): the env config "
                             "turns them off")
        self._macro_line_fork = None
        # The one room close (module docs "The one room close"): the MAP node a row under the afterstate nodes alone, as they.
        self.macro_one_room = bool(macro_one_room)
        if self.macro_one_room and self.macro_kinds is not None and not self.forced_rows:
            raise ValueError("macro_one_room closes a macro line at the first map selection screen after its root's step, a row only under "
                             "the env's afterstate nodes (\"sts\": {\"afterstate_nodes\": true}, the env's default for act and run "
                             "episodes since 2026-11-01): the env config turns them off")
        # The floors ahead close (module docs "The floors ahead close"): the map selection screen a row under the afterstate
        # nodes alone, as the one room close.
        self.macro_ahead = None if macro_ahead is None else int(macro_ahead)
        if self.macro_ahead is not None and self.macro_kinds is not None and not self.forced_rows:
            raise ValueError("macro_ahead closes a macro line at a map selection screen M floors ahead, a row only under the env's "
                             "afterstate nodes (\"sts\": {\"afterstate_nodes\": true}, the env's default for act and run episodes since "
                             "2026-11-01): the env config turns them off")
        # The waypoint log (module docs "The waypoint log"): the tables its sink gets (the agent's own by default), each one
        # of the pool's output block.
        self.macro_wp_log, self.macro_wp_sink = bool(macro_wp_log), macro_wp_sink
        self._wp_names = list(self.names if macro_wp_tables is None else macro_wp_tables)
        held = set(self.names) | set(self.schema.obs_tables) | set(self.schema.ring_tables)  # (the pool's output block: `_order`)
        if [t for t in self._wp_names if t not in held]:
            raise ValueError(f"macro_wp_tables {[t for t in self._wp_names if t not in held]} are not tables of the pool's rows "
                             f"(the observation tables {list(self.schema.obs_tables)}; the ring tables {list(self.schema.ring_tables)})")
        self._wp_obs_n = int(macro_wp_obs_base)  # the next row's id (a process's own range: module docs)
        self._macro_line_wplog = self._macro_line_end = None
        self._col_heart = self.schema.col("ep_stats", "heart_killed") if "heart_killed" in [c.name for c in self.schema["ep_stats"].columns] else None
        # The second W at the one room close (module docs of that name): the network (a path is loaded once per process:
        # `wnet.cached`), the tables it reads (each one of the pool's output block), the rows passed through it.
        self.macro_w_net, self._macro_line_wz, self._w_rows = None, None, 0
        self.macro_w_net_pass, self._w_store, self._w_distinct = macro_w_net_pass, {}, 0
        self._w_ran = {}
        if macro_w_net is not None:
            if self._col_heart is None:
                raise ValueError("macro_w_net values a line that ends the run by whether the Heart was killed (ep_stats.heart_killed): "
                                 "this schema has no such column")
            net = macro_w_net
            if isinstance(net, (str, os.PathLike)):
                from . import wnet

                # (under the one pass per call on CUDA: its trunk and tower compiled, `wnet.load_wnet`'s ``compiled``: the same
                # logits to float32 rounding, the class of the per-call pass itself; a pass per wave keeps the eager network of before)
                net = wnet.cached(os.fspath(net), self.schema, self.device, env,
                                  compiled=macro_w_net_pass == "call" and wnet.can_compile(self.device))
            self.macro_w_net = net
            self._w_names = list(getattr(net, "tables", None) or self.names)
            if [t for t in self._w_names if t not in held]:
                raise ValueError(f"macro_w_net reads the tables {[t for t in self._w_names if t not in held]}, which are not tables "
                                 f"of the pool's rows (the observation tables {list(self.schema.obs_tables)}; the ring tables "
                                 f"{list(self.schema.ring_tables)})")
        # The win-probability mode of the combat search (module docs of that name): a combat line's value is a win
        # probability and nothing else; everything whose values would not be probabilities, or that the mode is not built
        # beside, is refused by name. None (the default): nothing below is read, the search of before bit for bit.
        self.combat_v_net, self.combat_w_net, self.combat_rerolls = None, None, 0
        self._cv_store, self._cv_distinct, self._reroll, self._pw_stats = {}, 0, None, {}
        if combat_v_net is None:
            if combat_w_net is not None:
                raise ValueError("combat_w_net (the W network read at the map selection screens of a won fight's rerolls) is the "
                                 "win-probability mode's: it needs combat_v_net")
            if combat_rerolls is not None:
                raise ValueError(f"combat_rerolls {combat_rerolls!r} (the rerolls of a line that wins its fight inside the horizon) "
                                 "is the win-probability mode's: it needs combat_v_net")
        else:
            self._combat_v_setup(combat_v_net, combat_w_net, combat_rerolls, held, hard, expert, macro_async, macro_beta)
        # The world check (module docs of that name): a diagnostic of the lockstep one room search; the closing rows' tables
        # it compares (every observation table and the row's ring facts, each one of the pool's output block).
        self.macro_world_check, self._wc_store, self._wc_trail = bool(macro_world_check), {}, {}
        if self.macro_world_check:
            if not self.macro_one_room:
                raise ValueError("macro_world_check records whether a one room line reads its determinized world: it needs macro_one_room")
            if macro_async:
                raise ValueError("macro_world_check reads each line's slot once its line set has closed, which the lockstep search "
                                 "keeps until the call's end: macro_async is refused beside it")
            if macro_k_max:
                raise ValueError(f"macro_world_check compares the worlds of one line set: the adaptive expansion (macro_k_max "
                                 f"{macro_k_max}) is refused beside it")
            if not getattr(env, "world_sig_fields", None):
                raise ValueError("macro_world_check reads the pool's world signature (VecEnv.pool_world_sig), which this env's game "
                                 "does not have")
            ring = [t for t in ("terminated", "truncated", "outcome", "error_code", "events", "ep_stats") if t in self.schema.ring_tables]
            self._wc_names = list(dict.fromkeys(list(self.schema.obs_tables) + ring))
            if "hashes" not in self.schema.obs_tables:
                raise ValueError("macro_world_check fingerprints a line's rows by the observation's `hashes` table (schema 1.23)")
            n_hash = int(np.prod(self.schema["hashes"].shape))
            self._wc_w = np.random.default_rng(0x0E0E).integers(1, 2**63, size=n_hash, dtype=np.uint64) | np.uint64(1)
        # One world for world-independent lines (module docs of that name): a speed setting of the lockstep one room search
        # at a fixed K; everything it is not built or tested beside is refused by name.
        self.macro_one_world = bool(macro_one_world)
        if self.macro_one_world:
            if not self.macro_one_room:
                raise ValueError("macro_one_world plays a one room line that reads nothing of its determinized world in one world "
                                 "instead of K: it needs macro_one_room")
            if macro_async:
                raise ValueError("macro_one_world reads the world-0 lines' slots as the lockstep walk steps them and starts the "
                                 "other worlds' lines inside that walk (the asynchronous engine frees a line's slot when it closes "
                                 "and walks no line set): macro_async is refused beside it")
            if macro_k_max:
                raise ValueError(f"macro_one_world gives an option's K worlds one line's value, on which the adaptive expansion's "
                                 f"rule (macro_k_max {macro_k_max}) is not built: a fixed K (macro_k_max 0)")
            if k_kinds:
                raise ValueError(f"macro_one_world is built for one K at every root: K by kind (macro_k_kinds "
                                 f"{format_macro_k_kinds(k_kinds)}) is refused beside it")
            if self.macro_world_check:
                raise ValueError("macro_world_check compares the K worlds' lines of every option, which macro_one_world does not "
                                 "run: one or the other")
            if self.macro_wp_log:
                raise ValueError("macro_one_world copies a line's records to its option's other worlds, which is not built for the "
                                 "waypoint log's records (macro_wp_log): refused beside it")
            if expert is not None:
                raise ValueError("macro_one_world is not built for the expert search (expert): refused beside it")
            if not getattr(env, "world_sig_fields", None) or not hasattr(env, "pool_stopped"):
                raise ValueError("macro_one_world reads the pool's world signature and its stopped slots (VecEnv.pool_world_sig, "
                                 "VecEnv.pool_stopped), which this env's game does not have")
            self._ow_all = np.asarray([names_k.index(k) for k in ONE_WORLD_ALL_KINDS if k in names_k], dtype=np.int64)
            # (the early wave's output block, `_ow_early`: the asynchronous engine's wave-1 index, free here: it is refused)
            self.g_ow = int(groups if groups is not None else 1) + 1
        # The combat search by room (module docs "The combat search by room"): the hard class's settings and rooms.
        self.combat_hard = hard
        self._hard_rooms = None if hard is None else np.asarray([self.schema.code("room_symbol", r) for r in HARD_ROOMS], dtype=np.int64)
        # The x0-free macro critic (module docs "The x0-free macro critic"): W untrained at a fight's first decision, so no
        # macro line may close there (the old leaf; elite_boss's other fights) when the out-of-combat kinds are searched.
        self.w_at_x0 = bool(w_at_x0)
        if not self.w_at_x0 and self.macro_kinds is not None:
            if self.macro_leaf == "combat_start":
                raise ValueError("w_at_x0=False (the macro critic is not trained at a fight's first decision): macro_leaf='combat_start' "
                                 "prices a macro line there; use macro_leaf='fight_end'")
            if ROLLOUT_ROOMS[self.macro_rollout_rooms] is not None:
                raise ValueError(f"w_at_x0=False (the macro critic is not trained at a fight's first decision): macro_rollout_rooms "
                                 f"{self.macro_rollout_rooms!r} closes the other fights' lines there; use 'all' or 'to_elite_boss'")
        # The W tower (`encoding.model`'s module docs "The W tower"; the macro waves' pass): the macro waves' stack. With the
        # tower and the x0-free critic they take the routed pass (None): one policy, so the same logits; W out of combat,
        # where a macro line reads it; and the fights' plies (a rollout leaf's bulk) skip the tower, V standing at those rows,
        # which a line reads only after an engine error or an UNIMPLEMENTED cut (module docs "The x0-free macro critic":
        # "Left as before"), W being untrained there. Else "macro" (W at every row, as before). ``macro_one_pass`` (ppo.py
        # --search-macro-one-pass): "macro" with the tower too: one replay with the tower on every row instead of the routed
        # pass's two (measured cheaper at every size: B200 8k rows 36.4 vs 40.6 ms, 512 rows 4.9 vs 6.7; the design doc's §2b);
        # the lines' values are the same up to batch composition (one batch instead of two), and those rare error-cut rows
        # read W at a combat row, as every macro wave did before the tower.
        mod = getattr(agent, "_orig_mod", agent)
        self.macro_one_pass = bool(macro_one_pass)
        self.macro_stack = None if getattr(mod, "w_tower", None) is not None and not self.w_at_x0 and not self.macro_one_pass else "macro"
        # Under the second W (``macro_w_net``; module docs "The macro waves' one pass") the one pass skips the tower: stack
        # "combat", one replay of the trunk with the policy head (and V, unread). A macro line reads the policy network's
        # logits alone there (one policy head under ``stacks="shared"``: the same logits up to batch composition); every value
        # of its is the second network's or an end's (`_p_lines`), so the tower's W at its rows is computed for nothing. Not
        # under the waypoint log (its records' ``w`` is the wave's W at a MAP row: the tower's, kept) nor for a policy with
        # a V tower (the combat stack would run that tower at every row instead: nothing saved).
        if (self.macro_one_pass and macro_w_net is not None and getattr(mod, "w_tower", None) is not None and not self.w_at_x0
                and getattr(mod, "stacks", None) == "shared" and getattr(mod, "v_tower", None) is None and not macro_wp_log):
            self.macro_stack = "combat"
        rooms = ROLLOUT_ROOMS[self.macro_rollout_rooms]
        self._rollout_rooms = None if rooms is None else np.asarray([self.schema.code("room_symbol", r) for r in rooms], dtype=np.int64)
        # The dynamic leaf (module docs "The dynamic leaf"): under to_elite_boss the rooms whose fight's end closes a line
        # whatever its count of fights; None otherwise (a line closes after its N-th fight alone).
        rooms = CLOSE_ROOMS.get(self.macro_rollout_rooms)
        self._close_rooms = None if rooms is None else np.asarray([self.schema.code("room_symbol", r) for r in rooms], dtype=np.int64)
        self.col_room = self.schema.col("scalars", "room_kind")
        # (the floor refund's loss value of a line cut in a fight; the floors ahead close's test; the waypoint log's ``floor``)
        self.col_floor = self.schema.col("scalars", "floor")
        # Per line of the last macro search (`_to_combat_start_gen`): its plies in fights, the fights it
        # played into and whether it stood in a fight where it closed (``fight_end``; zeros otherwise).
        self._macro_line_counts: tuple[np.ndarray, ...] | None = None
        # K worlds at combat roots and the variance-adaptive expansion (module docs).
        self.combat_k, self.combat_k_max, self.combat_k_c = int(combat_k), int(combat_k_max), float(combat_k_c)
        # The expansion's contenders and standard error (module docs), and whether a call copies the roots' logits to the
        # host for them (`_root_logits`: an expansion on at either class of root).
        self.expand_rule, self.expand_se = str(expand_rule), str(expand_se)
        self._needs_logits = self.combat_k_max > 0 or (self.macro_k_max > 0 and self.macro_kinds is not None)
        self._ml_host = self._ml_np = None
        # The last combat search with K > 1 (tests and diagnostics): the root actions' envs ``par``
        # and actions ``act`` ``[P]``, their lines' values ``q [P, W]`` (NaN where a root action has
        # fewer worlds), the worlds per root action and whether its root was expanded; None otherwise.
        self.last_combat_k: dict | None = None
        self.outcome = {name: i for i, name in enumerate(self.schema.enums["outcome"])}
        self.cap_terminal = bool(cap_terminal)
        self.refused_surrogate = bool(refused_surrogate)
        self.cap_codes = np.asarray([self.outcome.get("TURN_CAP", -1), self.outcome.get("DECISION_CAP", -1)], dtype=np.int64)
        self.pin = bool(pin)
        # Waves above `chunk` rows are expanded and evaluated in chunks (`_expand`); None: twice
        # the agent's CUDA-graph batch under the jagged layout (`TransformerAgent.use_layout`; a
        # pool call costs about 2 ms of its own, so smaller chunks lose what the overlap gains),
        # else 0 (whole waves).
        if chunk is None:
            mod = getattr(agent, "_orig_mod", agent)
            runner = getattr(mod, "static", None)
            chunk = 2 * runner.graph_batch if runner is not None and getattr(mod, "layout", "") == "jagged" and mod.compiled else 0
        self.chunk = int(chunk)
        self.macro_chunk = self.chunk if self.chunk > 0 else MACRO_CHUNK_ROWS  # the macro waves' chunk (module docs)
        # The combat lines of a call go in `groups` interleaved sets (by env) when they are many
        # (`GROUP_MIN`); the combat and macro lines always interleave (`_interleave`). Default 1:
        # on speed1 two sets cost more host time (pool calls, launches) than they hide; a search
        # step is host-bound (about 120 ms of host work against 90 of GPU kernels in stage 1).
        self.groups = int(groups if groups is not None else 1)
        # The combat search by room (module docs): the hard roots' line set has an output block of its own, past the combat
        # sets' (0..groups - 1), the macro set's (groups) and the asynchronous engine's wave 1s' (groups + 1).
        self.g_hard = self.groups + 2
        # Identical leaf rows evaluated once (``ppo.py --search-dedup``; module docs): 1 in the
        # out-of-combat waves, 2 in every wave, 0 never.
        self.dedup = int(dedup)
        # `profiling.SearchProfile` (``ppo.py --search-profile``), or None.
        self.prof = profile
        self.rng = np.random.default_rng(det_seed)
        # The macro roots' stream, independent of the combat roots' (so a run that adds the
        # out-of-combat kinds sees the same combat seeds): K determinization seeds per env and
        # call. It is the first child of the seed sequence, as it was when a second child (the retired DECK_SELECT top-m's
        # Gumbel noise, 2026-11-06) was spawned beside it: `SeedSequence.spawn` keys children by their index, so the
        # stream's draws are the ones of before, bit for bit (tests/test_macro_search.py pins it).
        self.macro_rng = np.random.default_rng(np.random.SeedSequence(det_seed).spawn(1)[0])
        # The rows of the last call that were not searched (their roots could not be determinized):
        # bool [N], or None when no out-of-combat kind is searched and `refused_surrogate` is off
        # (module docs). Combat rows are flagged only under `refused_surrogate`.
        self.last_unsearched: np.ndarray | None = None
        # The last macro search, for tests and diagnostics: the env of every searched root
        # ``[M]``, the options expanded ``[M, 256]``, ``q_k`` per root and option ``[M, K, 256]``
        # (NaN where not expanded) and per line its env, root k, action, plies, close reason
        # (`CLOSE_REASONS` code), plies in a fight, whether it played into one, the fights it played into and
        # whether it stood in one where it closed (``combat_plies``, ``entered_fight``, ``fights``, ``in_fight``:
        # zeros under ``combat_start``; under ``to_elite_boss`` also ``at_elite_boss``: closed at an ELITE or a BOSS fight's
        # end); None when none ran. Under ``macro_k_kinds`` or ``macro_k_max``
        # also per root its worlds (``worlds``) and whether it was expanded (``expanded``), ``q_k`` ``[R, W, 256]`` (R the roots) with W
        # the most worlds of a root (NaN past a root's own), and the second line set's lines after the first's.
        self.last_macro: dict | None = None
        self.h0 = self.paid = None
        # The pool's output blocks, one per interleaved line set (`_Block`): the tables in this
        # order, the agent's runner's first (one copy per leaf pass spans them: speed track C3).
        mod = getattr(agent, "_orig_mod", agent)
        runner = getattr(mod, "static", None)
        first = list(runner.names) if runner is not None else []
        # Fast eager host-side options (`sts_bridge.search_torch`): CPU featurizer on CUDA eager passes
        # (eliminates GPU aten::nonzero / unique_rows syncs; bit-exact), within-world combat transposition
        # aliasing, and paired-world staged elimination for `combat_hard`.
        self.cpu_featurizer = bool(cpu_featurizer)
        self.combat_transposition = bool(combat_transposition)
        self.combat_hard_staged = self._parse_combat_hard_staged(combat_hard_staged)
        if self.combat_hard_staged is not None:
            self._needs_logits = True
        self._all_hash_tables = (list(range(min(17, self.schema["hashes"].shape[0])))
                                 if "hashes" in self.schema.obs_tables else [])
        # The env's derived tables (schema 1.23: `counts` and `hashes`) ride along the agent's tables into every
        # leaf pass's host batch when the runner reads a pass's sizes and groups from them (``--search-sizes env``;
        # `graphs.StaticRunner.wants_env_sizes`) OR when eager host-side row dedup (`dedup > 0`) or combat
        # transposition aliasing uses `hashes`.
        has_env_aux = all(n in self.schema.obs_tables for n in ("counts", "hashes"))
        aux = list(runner.aux_names) if runner is not None and self.pin and getattr(mod, "layout", "") == "jagged" \
            and runner.wants_env_sizes() and all(n in self.schema.obs_tables for n in runner.aux_names) else []
        if not aux and (self.dedup > 0 or self.combat_transposition) and has_env_aux:
            aux = ["counts", "hashes"]
        self._dedup_table_idx = ([self.schema.obs_tables.index(n) for n in self.names if n in self.schema.obs_tables]
                                 if has_env_aux else [])
        self._leaf_names = list(dict.fromkeys(self.names + aux))
        self._order = list(dict.fromkeys(first + aux + self.names + list(self.schema.obs_tables) + list(self.schema.ring_tables)))
        self._blocks: dict[int, _Block] = {}
        self._grow(self.n * CHILDREN_PER_ROOT)
        # The slots the current call held when the pool was cleared (`_pool_clear`; `improve`'s ``pool_slots``).
        self._pool_peak = 0
        self.last: dict[str, float] = {}
        # The call's roots' values on their way to the host (`_roots`) and there (`_root_values`).
        self._vroot = None
        self._vroot_np: np.ndarray | None = None
        self._combat: tuple[torch.Tensor, torch.Tensor] | None = None  # the combat roots' (qfull, legal) of the last call
        # The combat roots the determinizer refused in the last call (env ids; None: none), whose rows of `legal` stay set;
        # the combat root actions all of whose wave-1 children errored ((envs, actions); None: none); the macro roots'
        # options with a searched q (expanded, not every line errored at the root option: [R, 256] on the device). The
        # improved root value's bookkeeping (`_root_value`).
        self._refused: np.ndarray | None = None
        self._errored: tuple[np.ndarray, np.ndarray] | None = None
        self._macro_valued: torch.Tensor | None = None
        # The last call's improved root value (module docs "The improved root value"): float32 [N] on the device, NaN
        # where no root was searched; None before the first call.
        self.last_root_value: torch.Tensor | None = None
        self._qlegal = None
        self.last_combat_roots = np.zeros(0, dtype=np.int64)
        self.last_expert_rows = None
        # The last second ply: the wave-1 children it expanded and their expanded actions
        # ``[S, 256]`` (tests and diagnostics; ``None`` when no second ply ran).
        self.last_second_ply: tuple[torch.Tensor, torch.Tensor] | None = None
        # The asynchronous macro search (module docs "The asynchronous macro search"): the out-of-combat roots' lines run in
        # the engine's waves across calls while the env acts by the policy there; None (the default): the search of before.
        self.macro_async = bool(macro_async)
        self._async = None
        self._combat_slots = []
        if int(macro_async_rows) != macro_async_rows or macro_async_rows < 0:
            raise ValueError(f"macro_async_rows (the open lines below which a call launches no further wave; 0: every call runs its "
                             f"lines to their ends) must be an integer >= 0, not {macro_async_rows}")
        if int(macro_async_max_lines) != macro_async_max_lines or macro_async_max_lines < 1:
            raise ValueError(f"macro_async_max_lines (the lines held above which a call keeps launching waves) must be an integer "
                             f">= 1, not {macro_async_max_lines}")
        self.macro_async_rows, self.macro_async_max_lines = int(macro_async_rows), int(macro_async_max_lines)
        if self.macro_async:
            if self.macro_kinds is None:
                raise ValueError("macro_async runs the out-of-combat roots' lines asynchronously: kinds names no out-of-combat kind")
            if self.depth == 2:
                raise ValueError("macro_async is untested with the second ply (depth 2) and refuses it; use depth 1")
            if expert is not None and float(expert.get("frac") or 0.0) != 0.0:
                raise ValueError("macro_async is not built beside the expert search (expert): the expert's macro roots run in lockstep "
                                 "and read last_macro, which the engine does not keep; use one or the other in this version")
            self._async = MacroAsync(self)
        # The expert search on a slice of roots (module docs): a second `Lookahead` from these settings with the dict's
        # overrides, run by `improve` after the regular search; None (or ``frac`` 0) is the search of before, bit for bit.
        self.expert = None
        if expert is not None:
            if expert.get("frac") is None:
                raise ValueError(f"expert (the expert search's settings) needs 'frac', the fraction of the searched roots it takes: {expert!r}")
            unknown = sorted(set(expert) - EXPERT_OVERRIDES - {"frac"})
            if unknown:  # at frac 0 too: a misspelt override is never silent
                raise ValueError(f"expert settings {unknown} are not among the overrides {sorted(EXPERT_OVERRIDES)}")
            self.expert = Expert(self, expert) if float(expert["frac"]) != 0.0 else None
        # The staged macro search (module docs "The staged macro search"): this search is its stage 1; the screen's and the
        # confirmation's `Lookahead`s from these settings, run by `improve` after the regular call; None is the search of
        # before, bit for bit.
        self.staged = None
        if staged is not None:
            if self.macro_kinds is None:
                raise ValueError("macro_staged stages the out-of-combat roots' search: kinds names no out-of-combat kind")
            self.staged = Staged(self, staged)

    @staticmethod
    def _parse_combat_hard_staged(spec: dict | str | None) -> dict | None:
        """Paired-world successive-elimination staged screening for `combat_hard` under `combat_v_net`.
        Presets:
          - 'speed':    K1=12 -> SE-screen -> K2=52 (turns=3, c=2.0, margin=0.015)
          - 'strength': K1=12 -> SE-screen -> K2=96 (turns=3, c=2.2, margin=0.015)
          - 'deep4':    K1=12 -> SE-screen -> K2=52 (turns=4, c=2.0, margin=0.015)
        """
        if spec is None or spec is False or spec == "" or spec == "off":
            return None
        presets = {
            "speed": {"k1": 12, "k2": 52, "turns2": 0, "c": 2.0, "margin": 0.015, "se_floor": 0.005},
            "strength": {"k1": 12, "k2": 96, "turns2": 0, "c": 2.2, "margin": 0.015, "se_floor": 0.005},
            "deep4": {"k1": 12, "k2": 52, "turns2": 4, "c": 2.0, "margin": 0.015, "se_floor": 0.005},
        }
        if isinstance(spec, str):
            key = spec.strip().lower()
            if key not in presets:
                raise ValueError(f"combat_hard_staged must be one of {sorted(presets)} or a dict, not {spec!r}")
            return dict(presets[key])
        if isinstance(spec, dict):
            base = dict(presets["speed"])
            base.update(spec)
            return base
        raise ValueError(f"combat_hard_staged must be a preset name, dict, or None, not {spec!r}")

    def _combat_v_setup(self, v_net, w_net, rerolls, held: set, hard: dict | None, expert, macro_async: bool, macro_beta) -> None:
        """`__init__`'s part for the win-probability mode of the combat search (``combat_v_net``; module docs of that name):
        the refusals, by name (everything whose value is in the reward's units or that the mode is not built beside); the
        two networks (a path is loaded once per process, `wnet.cached`, its trunk and tower compiled on CUDA as under
        ``macro_w_net_pass="call"``: the mode's passes are one per line set per call), the tables they read, each one of
        the pool's output block (``held``); the helper `Lookahead` of the rerolls (`_reroll_gen`): this search's settings
        with the one room close and ``combat_w_net`` as its second W, on the same env and policy."""
        s = self.settings
        mode = "combat_v_net (the win-probability mode of the combat search: a combat line's value is a win probability)"
        for name, net in (("combat_v_net", v_net), ("combat_w_net", w_net)):
            if net is not None and not (isinstance(net, (str, os.PathLike)) or callable(net)):
                raise ValueError(f"{name} must be a module net(obs) -> logits [B] (`wnet.WNet`'s contract), or a fit's checkpoint "
                                 f"path, not {net!r}")
        if w_net is None:
            raise ValueError(f"{mode} values a line that wins its fight by the W network at the next map selection screen: it "
                             "needs combat_w_net")
        n = COMBAT_REROLLS if rerolls is None else rerolls
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError(f"combat_rerolls (the rerolls of a line that wins its fight inside the horizon) must be an integer "
                             f">= 0 (0: no redraw, the line's own world), not {rerolls!r}")
        if self.horizon != "turn":
            raise ValueError(f"{mode} reads V at a turn boundary: it needs horizon='turn', not {self.horizon!r}")
        if self.depth != 1:
            raise ValueError(f"{mode} has no second ply: depth must be 1, not {self.depth}")
        if self.combat_exit != "w":
            raise ValueError(f"{mode}: the combat exit term (combat_exit {self.combat_exit!r}: C + W(y') - W(y°) in the reward's "
                             "units) is refused beside it; pass combat_exit='w' (the term is not read: a line that leaves its "
                             "fight is valued by its rerolls)")
        if self.combat_charges:
            raise ValueError(f"{mode}: the combat charges (combat_charges {self.combat_charges!r}: prices in the reward's units) "
                             "are refused beside it; pass combat_charges='' (none)")
        if int(s["combat_k_max"]) or (hard is not None and hard["k_max"]):
            raise ValueError(f"{mode}: the adaptive expansion (combat_k_max {s['combat_k_max']}, combat_hard's k_max "
                             f"{0 if hard is None else hard['k_max']}: margins in the reward's units over every world) is not "
                             "built for it (a world may be left out of an option's mean): use a fixed K")
        if self.turn_cost > 0 or self.fk_penalty > 0:
            raise ValueError(f"{mode}: turn_cost {self.turn_cost} and free_kill_penalty {self.fk_penalty} are terms in the "
                             "reward's units: both must be 0")
        if expert is not None and float(expert.get("frac") or 0.0) != 0.0:
            raise ValueError(f"{mode} is not built beside the expert search (expert): its second Lookahead would mix the two "
                             "units at one root")
        if macro_async:
            raise ValueError(f"{mode} is built in the lockstep search alone (the search play time runs: its rerolls hold the "
                             "pool until the call's end): macro_async, the trainer's engine, is refused beside it")
        if not self.close_on_win:
            raise ValueError(f"{mode}: a fight won straight into another fight (A20's first Act 3 boss into the second) is "
                             "valued by V at the won row, the next fight's first turn start: it needs close_on_win=True")
        if self._col_heart is None:
            raise ValueError(f"{mode} values a line that ends the run by whether the Heart was killed (ep_stats.heart_killed): "
                             "this schema has no such column")
        cfg = getattr(self.env, "config", None) or {}
        episode = (cfg.get("sts") or {}).get("episode", "combat") if cfg.get("game", "sts") == "sts" else cfg.get("game")
        if episode != "run":
            raise ValueError(f"{mode} is the run's win probability (a fight won is valued at the next map selection screen): it "
                             f"needs run episodes (\"sts\": {{\"episode\": \"run\"}}), not {episode!r} episodes")
        if not self.forced_rows:
            raise ValueError(f"{mode} plays a won fight's rerolls to the next map selection screen, a row only under the env's "
                             "afterstate nodes (\"sts\": {\"afterstate_nodes\": true}, the env's default for run episodes since "
                             "2026-11-01): the env config turns them off")
        if self.macro_kinds is not None and macro_beta is None:
            raise ValueError(f"{mode}: beta now multiplies a probability at the combat roots, and macro_beta None would follow "
                             "it at the out-of-combat roots searched beside them: give macro_beta (the macro roots' own scale)")

        def load(net):
            if isinstance(net, (str, os.PathLike)):
                from . import wnet

                return wnet.cached(os.fspath(net), self.schema, self.device, self.env, compiled=wnet.can_compile(self.device))
            return net

        self.combat_v_net, self.combat_w_net, self.combat_rerolls = load(v_net), load(w_net), int(n)
        self._cv_names = list(getattr(self.combat_v_net, "tables", None) or self.names)
        for name, tabs in (("combat_v_net", self._cv_names), ("combat_w_net", list(getattr(self.combat_w_net, "tables", None) or self.names))):
            if [t for t in tabs if t not in held]:
                raise ValueError(f"{name} reads the tables {[t for t in tabs if t not in held]}, which are not tables of the "
                                 f"pool's rows (the observation tables {list(self.schema.obs_tables)}; the ring tables "
                                 f"{list(self.schema.ring_tables)})")
        # The rerolls' walker (`_reroll_gen`): the one room close's machinery reads its `Lookahead`'s own macro settings, so
        # the copies are played by a second `Lookahead` on this env and policy: these settings with the one room close,
        # ``combat_w_net`` as its second W in one pass per call, no exit term, no charges, no mode, one K, no log; the
        # ceiling at least `AHEAD_CEILING` (a copy whose redraw leaves it in its fight plays the fight out; a copy the ceiling
        # cuts has no value). Its macro waves skip the policy's own W tower where the one pass can (``macro_one_pass``:
        # module docs "The macro waves' one pass"; the walk reads the policy's logits alone).
        mod = getattr(self.agent, "_orig_mod", self.agent)
        towerless = (getattr(mod, "w_tower", None) is not None and not s["w_at_x0"] and getattr(mod, "stacks", None) == "shared"
                     and getattr(mod, "v_tower", None) is None)
        try:
            self._reroll = Lookahead(self.env, self.agent, self.tables, self.device, **{
                **s, "combat_v_net": None, "combat_w_net": None, "combat_rerolls": None,
                "macro_leaf": "fight_end", "macro_rollout_rooms": "all", "macro_fights": 1, "macro_one_room": True, "macro_ahead": None,
                "macro_waypoint": False, "macro_waypoint_map": False, "macro_fork": False,
                "macro_w_net": self.combat_w_net, "macro_w_net_pass": "call", "macro_one_pass": bool(s["macro_one_pass"]) or towerless,
                "macro_k_kinds": None, "macro_k_max": 0, "macro_one_world": False, "macro_world_check": False, "macro_staged": None,
                "expert": None, "macro_async": False, "macro_delta": 0.0, "macro_act_temp": None,
                "macro_wp_log": False, "macro_wp_sink": None, "macro_wp_tables": None, "macro_wp_obs_base": 0,
                "macro_ceiling": max(int(s["macro_ceiling"]), AHEAD_CEILING),
                "combat_hard": None, "combat_hard_staged": None, "combat_transposition": False,
                "combat_exit": "w", "combat_charges": "", "exit_snapshots": None, "charges": None,
                "combat_exit_w_net": None, "combat_exit_w_scale": None})
        except ValueError as e:
            raise ValueError(f"{mode}: the rerolls' walker (a Lookahead of these settings under the one room close) refuses them: "
                             f"{e}") from None

    def _exit_w_setup(self, net, scale, combat_exit: str, combat_v_net, kinds, macro_w_net, env, tables) -> None:
        """`__init__`'s part for the separate W in the combat exit term (``combat_exit_w_net``; module docs of that name): the
        refusals, by name (nothing to price, the win-probability mode, no multiplier, the macro lines that would still read
        the policy's own W, tables the pool's block lacks), the network (a path is loaded once per process, `wnet.cached`,
        eager float32) and ``exit_w``, the `wnet.ScaledW` the exit pass and the charges' tracker read; ``_xw_names`` its
        tables."""
        what = "combat_exit_w_net (the separate W in the combat exit term)"
        if combat_v_net is not None:
            raise ValueError(f"{what} is refused beside combat_v_net (the win-probability mode of the combat search): the mode values a "
                             "line that leaves its fight by its own combat_w_net over its rerolls and has no exit term to price")
        if combat_exit != "const_diff":
            raise ValueError(f"{what} prices the W differences of the combat exit term C + W(y') - W(y°) and of the combat charges "
                             f"(which need the term): combat_exit {combat_exit!r} has none; it needs combat_exit='const_diff'")
        if scale is None:
            raise ValueError(f"{what} needs combat_exit_w_scale, the multiplier of its win probabilities in the reward's units (the "
                             "user's 4, 2026-11-18): it has no default")
        if not (isinstance(net, (str, os.PathLike)) or callable(net)):
            raise ValueError(f"{what} must be a module net(obs) -> logits [B] (`wnet.WNet`'s contract), or a W fit's checkpoint "
                             f"path, not {net!r}")
        if names_macro_kind(kinds) and macro_w_net is None:
            raise ValueError(f"{what}: the out-of-combat kinds searched (kinds {kinds!r}) value their macro lines with the policy's "
                             "own W, which the separate W replaces wherever W is read (the user, 2026-11-18): search the combat "
                             "kinds alone (kinds='combat'), or give macro_w_net (the second W at the one room close)")
        if isinstance(net, (str, os.PathLike)):
            from . import wnet

            net = wnet.cached(os.fspath(net), self.schema, self.device, env)
        from .wnet import ScaledW

        try:
            self.exit_w = ScaledW(net, scale)
        except ValueError as e:
            raise ValueError(f"{what}: combat_exit_w_scale {scale!r}: {e}") from None
        self._xw_names = list(dict.fromkeys(self.exit_w.tables or (list(tables) + ["mask"])))
        held = set(self.schema.obs_tables) | set(self.schema.ring_tables)
        if [t for t in self._xw_names if t not in held]:
            raise ValueError(f"{what} reads the tables {[t for t in self._xw_names if t not in held]}, which are not tables of the "
                             f"pool's rows (the observation tables {list(self.schema.obs_tables)}; the ring tables "
                             f"{list(self.schema.ring_tables)})")

    def _grow(self, k: int, g: int = 0) -> None:
        old = self._blocks.get(g)
        cap = max(k, 2 * old.cap if old else 0)
        self._blocks[g] = _Block(self.schema, self._order, cap, self.pin)

    def _wave(self, k: int, g: int = 0) -> dict[str, np.ndarray]:
        """Line set ``g``'s block laid out for a wave of ``k`` rows (grown first if needed): every
        table a ``[k, ...]`` numpy array, what the pool writes (`_Block.views`)."""
        if g not in self._blocks or k > self._blocks[g].cap:
            self._grow(k, g)
        return self._blocks[g].views(k)

    # Line set 0's block (the one block of a search without interleaving): the tables of its last
    # wave (numpy; ``block_t`` the same as tensors sharing the memory) and its capacity in rows.
    block = property(lambda self: self._blocks[0].np)
    block_t = property(lambda self: {name: torch.from_numpy(a) for name, a in self._blocks[0].np.items()})
    capacity = property(lambda self: self._blocks[0].cap)

    # -- the reward state of the roots --------------------------------------------------------
    def reset(self, monsters: np.ndarray) -> None:
        """The state from the first observations' ``monsters [N, rows, cols]``."""
        if self.rule is not None:
            self.h0 = self.rule.enemy_hp(monsters).astype(np.float64)
            self.paid = np.zeros_like(self.h0)
        self._share_state()

    def advance(self, events: np.ndarray, done: np.ndarray, next_monsters: np.ndarray, stats: np.ndarray | None = None) -> None:
        """After an env step: its ``events [N, E]``, ``done [N]``, the observation after it and
        (the rule's `needs_stats`: heart runs, the floor refund) its ``ep_stats [N, S]``."""
        if self.rule is not None:  # (the reward itself is unused: ``terminal`` is ``done``, for the floor refund's check)
            _, self.h0, self.paid = self.rule.step(
                self.h0, self.paid, events, done.astype(np.float64), self.rule.enemy_hp(next_monsters), stats, terminal=done
            )
        self._share_state()

    # -- the determinization streams' state (a play journal's resume: `sts_train.play_journal`) --------------------------
    def rng_state(self) -> dict:
        """The state of the search's random streams, as JSON holds it: the combat roots' determinization stream
        (``rng``: one draw of N per call that has a combat root), the macro roots' (``macro_rng``: N x macro_k per call
        when an out-of-combat kind is searched) and, with an expert search, its roots' draw and its own `Lookahead`'s
        two; with the staged macro search (``staged``: module docs "The staged macro search") its later stages' own
        `Lookahead`s' two each (``screen``, absent with the screen off, and ``confirm``: each draws N x its K per call, a
        root or none), ``macro_rng`` being stage 1's. Reading it draws nothing. Set back with `set_rng_state`, the calls that follow draw the worlds they would
        have drawn (the streams are the search's only memory of the calls before: every other piece of a call is a
        function of the rows and of the trackers `search_policy`'s ``observe`` rebuilds)."""
        out = {"rng": self.rng.bit_generator.state, "macro_rng": self.macro_rng.bit_generator.state}
        if self.expert is not None:
            out["expert"] = {"rng": self.expert.rng.bit_generator.state, "la": self.expert.la.rng_state()}
        if self.staged is not None:
            out["staged"] = {name: la.rng_state() for name, la in self.staged.stages()}
        return out

    def set_rng_state(self, state: dict) -> None:
        """The streams put at a state `rng_state` gave (of a search built from the same settings: the same streams)."""
        self.rng.bit_generator.state = state["rng"]
        self.macro_rng.bit_generator.state = state["macro_rng"]
        if self.expert is not None and state.get("expert") is not None:
            self.expert.rng.bit_generator.state = state["expert"]["rng"]
            self.expert.la.set_rng_state(state["expert"]["la"])
        if self.staged is not None:  # (a state without them is another search's: a KeyError, never a silent restart)
            for name, la in self.staged.stages():
                la.set_rng_state(state["staged"][name])

    def set_elite_bonus(self, b: float) -> None:
        """The annealed elite bonus's ``b`` for the calls to come (module docs "The annealed elite bonus"; the trainer sets it
        at each update's first step), the expert's search's too. 0: none. Refused (b > 0) under ``"semi"`` with the exit ``w``
        (`rewards.elite_bonus_exit_refusal`: V's leave value ``c_w * W(y')`` would carry the elite wins ahead)."""
        if not b >= 0:
            raise ValueError(f"the elite bonus is a bonus: need b >= 0, not {b}")
        if b and self.combat_v_net is not None:
            raise ValueError(f"the elite bonus {PW_UNITS}")
        why = elite_bonus_exit_refusal(self.chains, self.combat_exit) if b else None
        if why:
            raise ValueError(f"the elite bonus {why}")
        self.elite_bonus = float(b)
        if self.expert is not None:
            self.expert.la.set_elite_bonus(b)

    def _elite_bonus_rows(self, events: np.ndarray, act: np.ndarray, macro_wave: bool) -> np.ndarray | None:
        """A wave's elite bonus per child (float64 ``[k]``), or None where it pays none (module docs "The annealed elite
        bonus"): ``b`` at a child whose step won an elite fight of Acts 1-3 (`rewards.elite_bonus_wins`: ``events`` the
        children's, ``act`` their ``scalars.act``, the act the step was taken in), in the waves whose rule is the trainer's
        chain that pays it: the macro lines' waves under ``"semi"`` (their in-fight steps included: a ``fight_end`` line's
        elite), every wave under ``"step"``; never a combat wave under ``"semi"`` (V's chain)."""
        b = self.elite_bonus
        if not b or (self.chains == "semi" and not macro_wave):
            return None
        wins = elite_bonus_wins(events, act, self.col_elite)
        if not wins.any():
            return None
        self._elite_paid += int(wins.sum())
        return wins * b

    def set_key_bonus(self, k) -> None:
        """The annealed key bonus's triple (ruby, emerald, sapphire) for the calls to come (module docs "The annealed key and
        boss bonuses"; the trainer sets it at each update's first step), the expert's search's too. Zeros (or None): none.
        Refused (a value above 0) under ``"semi"`` with the exit ``w`` (`rewards.milestone_exit_refusal`)."""
        self.key_bonus = self._milestone_triple(k, "the key bonus", "the keys still to obtain")
        if self.expert is not None:
            self.expert.la.set_key_bonus(k)

    def set_boss_bonus(self, b) -> None:
        """The annealed boss bonus's triple (Acts 1-3) for the calls to come (`set_key_bonus`'s rules), the expert's too."""
        self.boss_bonus = self._milestone_triple(b, "the boss bonus", "the boss wins still ahead")
        if self.expert is not None:
            self.expert.la.set_boss_bonus(b)

    def _milestone_triple(self, v, what: str, ahead: str) -> np.ndarray | None:
        """`set_key_bonus`'s and `set_boss_bonus`'s check: three values >= 0 (float64), None for zeros or None."""
        if v is None:
            return None
        v = np.asarray(v, dtype=np.float64).reshape(-1)
        if v.shape != (3,) or not (np.isfinite(v).all() and (v >= 0).all()):
            raise ValueError(f"{what} is three values >= 0, not {v}")
        if not v.any():
            return None
        if self.combat_v_net is not None:
            raise ValueError(f"{what} {PW_UNITS}")
        why = milestone_exit_refusal(self.chains, self.combat_exit, ahead)
        if why:
            raise ValueError(f"{what} {why}")
        return v

    def _pays_keys(self, macro: bool) -> bool:
        """Whether a wave pays the key bonus (module docs): the bonus on and the wave's chain the one that pays it (a macro
        lines' wave, or any wave under ``"step"``): its parents' key flags are then passed (`_key_root`, `_key_kw`)."""
        return getattr(self, "key_bonus", None) is not None and (macro or self.chains != "semi")

    def _key_root(self, ring: dict[str, np.ndarray], slot: int, envs: np.ndarray, macro: bool = False) -> dict:
        """`_expand`'s ``key_parent`` keyword for a wave whose parents are the roots of ``envs`` at ring slot ``slot`` (module
        docs "The annealed key and boss bonuses"): their rows' key flags (``[k, 3]``); nothing when the key bonus is off or the
        wave's chain never pays it (a combat wave under ``"semi"``)."""
        if not self._pays_keys(macro):
            return {}
        return {"key_parent": ring["scalars"][slot][np.asarray(envs)][:, self.col_keys]}

    def _key_kw(self, w: dict, idx: np.ndarray, macro: bool = False) -> dict:
        """`_expand`'s ``key_parent`` keyword for a wave whose parents are rows ``idx`` of wave ``w`` (their ``keys``)."""
        if not self._pays_keys(macro) or "keys" not in w:
            return {}
        return {"key_parent": w["keys"][idx]}

    def _milestone_rows(self, block: dict[str, np.ndarray], k: int, done: np.ndarray, key_parent: np.ndarray | None,
                        macro_wave: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
        """A wave's key and boss bonuses per child (float64 ``[k]``, or None where none is paid) and its children's key flags
        (``[k, 3]``, or None without ``key_parent``; module docs "The annealed key and boss bonuses"): a key's ``k`` at a child
        whose key flag is 1 where its parent's (``key_parent``) was 0, the step not done (`rewards.key_gains`); a boss's ``b``
        of the step's act at a child whose step won a boss fight of Acts 1-3 (``events.boss_won``; the act of the step's
        decision, the child's ``scalars.act`` less its ``events.act_delta``). Only in the waves whose rule is the trainer's
        chain that pays them: the macro lines' waves under ``"semi"``, every wave under ``"step"``."""
        if self.chains == "semi" and not macro_wave:
            return None, None
        out, keys = None, None
        if key_parent is not None and self.key_bonus is not None:
            keys = block["scalars"][:k][:, self.col_keys].copy()
            gained = key_gains(np.asarray(key_parent), keys, done) & (self.key_bonus > 0)
            if gained.any():
                self._key_paid += int(gained.sum())
                out = gained @ self.key_bonus
        if getattr(self, "boss_bonus", None) is not None:
            ev = block["events"][:k]
            act = block["scalars"][:k, self.col_act].astype(np.int64) - ev[:, self.col_act_delta]
            bb = np.where(boss_bonus_wins(ev, act, self.col_boss), np.concatenate([[0.0], self.boss_bonus])[np.clip(act, 0, 3)], 0.0)
            if bb.any():
                self._boss_paid += int((bb > 0).sum())
                out = bb if out is None else out + bb
        return out, keys

    def set_potion_tax(self, t: float, fights=None) -> None:
        """The annealed hallway potion tax's ``t`` for the calls to come (module docs "The annealed hallway potion tax"; the
        trainer sets it at each update's first step), and ``fights``, the trainer's `rewards.HallwayFights` over this search's
        envs (observed after every env step: its ``hall`` says which roots stand in a hallway fight); the expert's search's
        too. 0: none (nothing read)."""
        if not t >= 0:
            raise ValueError(f"the hallway potion tax is a cost's size: need t >= 0, not {t}")
        if t and self.combat_v_net is not None:
            raise ValueError(f"the hallway potion tax {PW_UNITS}")
        if t and (fights is None or len(fights.hall) != self.n):
            raise ValueError(f"the hallway potion tax needs the trainer's hallway tracker over this search's {self.n} envs, not {fights!r}")
        self.potion_tax, self.tax_fights = float(t), fights
        if self.expert is not None:
            self.expert.la.set_potion_tax(t, fights)

    def _tax_root(self, ring: dict[str, np.ndarray], slot: int, envs: np.ndarray, macro: bool = False) -> dict:
        """`_expand`'s ``tax_parent`` keyword for a wave whose parents are the roots of ``envs`` at ring slot ``slot`` (module
        docs "The annealed hallway potion tax"): their rows' turn and whether each stands in a hallway fight (the trainer's
        tracker); nothing when the tax is off or the wave's chain never pays it (``macro``: the macro lines' waves, under
        ``"semi"`` W's)."""
        if not getattr(self, "potion_tax", 0.0) or (macro and self.chains == "semi"):
            return {}
        return {"tax_parent": (ring["scalars"][slot][envs, self.col_turn], self.tax_fights.hall[envs])}

    def _tax_kw(self, w: dict, idx: np.ndarray, macro: bool = False) -> dict:
        """`_expand`'s ``tax_parent`` keyword for a wave whose parents are rows ``idx`` of wave ``w`` (their turn and
        ``hall``, `_tax_root`'s); nothing when the tax is off or the wave's chain never pays it."""
        if not getattr(self, "potion_tax", 0.0) or (macro and self.chains == "semi"):
            return {}
        return {"tax_parent": (w["turn"][idx], w["hall"][idx])}

    def _share_state(self) -> None:
        """The expert's reward state is this search's (module docs "Expert iteration on a slice of roots"): its ``h0`` and
        ``paid`` are the same arrays (the rule's `step` returns new ones and the lines read copies, so nothing writes them)."""
        if self.expert is not None:
            self.expert.la.h0, self.expert.la.paid = self.h0, self.paid
        if self.staged is not None:  # the staged macro search's later stages read the same roots (module docs)
            for _, la in self.staged.stages():
                la.h0, la.paid = self.h0, self.paid

    # -- the lookahead ------------------------------------------------------------------------
    def _expand(
        self, parents: np.ndarray, actions: np.ndarray, h0: np.ndarray, paid: np.ndarray, v_fallback,
        in_place: bool = False, split: bool = True, g: int = 0, wave: tuple[str, int] = ("combat", 0),
        parent_turn: np.ndarray | None = None, envs: np.ndarray | None = None, parent_chg: np.ndarray | None = None,
        parent_dg: np.ndarray | None = None, tax_parent: tuple[np.ndarray, np.ndarray] | None = None,
        key_parent: np.ndarray | None = None, exit_before: np.ndarray | None = None, w_armed: np.ndarray | None = None,
        w_floor: np.ndarray | None = None,
    ) -> _Wave:
        """One wave: the children of the (pool slot, action) pairs, evaluated. Returns a `_Wave`
        (a dict): ``ids`` (the children's slots), ``done``/``err``/``term``/``trunc`` (numpy bool),
        ``r`` (numpy float32, the step's reward), ``logits`` and ``mask`` (torch, the children's
        own decisions), ``h0``/``paid`` (numpy, the reward state after the step), ``turn``,
        ``kind`` and ``outcome`` (numpy, the children's); and, after the wave's one wait for the
        GPU (`_resolve`, on first use), ``v`` (numpy float32: the leaf value, ``c_w``-weighed where
        a combat leaf left combat, the parent's where the child is blank), ``q = r + gamma * (1 -
        terminated) * v`` (numpy float32; the parent's value where the child errored) and
        ``_acts`` (the argmax of every child's masked logits, `_actions`). ``v_fallback``: the
        parents' values (numpy float32 ``[k]``, ``("root", envs)`` for the roots' values of the
        call (`_root_values`), ``("wave", w, idx)`` for rows ``idx`` of an earlier wave ``w``, read
        when this one is resolved, or a tensor). ``in_place``: the slots ``parents`` (distinct) are
        stepped in place instead (``pool_step``: a line's playout after its root option or action,
        the macro and the combat lines alike), and ``ids`` are those slots. ``split``: the wave may
        go in chunks (below), each chunk's rows expanded or stepped by their own pool call
        (``pool_step`` takes slots of any waves, so a chunked wave's children are stepped in place
        later in chunks of their own); False keeps the wave whole (the macro lines' waves at the old leaf up to
        `MACRO_WHOLE_MAX` rows: their batch composition unchanged; a macro wave's chunk is
        ``macro_chunk``, the runner's or `MACRO_CHUNK_ROWS` without one). ``g``: the line set
        (its own output block). ``wave``: whose wave (``combat``, ``combat2``: the second ply,
        ``macro``) and its ply (0: the roots' children), for ``dedup`` and the profile. The values
        and the actions come back in one copy behind an event (speed track C2: the bookkeeping on
        them is numpy, the device's operations in its order), so a line set waits for its own
        leaves only. Nothing here waits for the GPU but the leaf pass's own sizes. ``envs``: the
        rows' root envs (a combat wave under the combat exit term: their pre-fight snapshots,
        `_exit_pass`; the children that left combat alive take ``C + W(y') - W(y°)`` in `_resolve`), and under the env's
        reward-potion rule ``exit_before`` the parents' ``potions`` tables (the rows the exit steps leave: their claims go
        into y°, `combat_exit.ExitSnapshots.ycirc`; the wave keeps its children's as ``potions``).
        ``parent_chg`` (the combat charges: module docs "The combat charges"): the parents' in-line charge so far
        (``[k]`` float32; None: the roots', 0), and under the gold item ``parent_dg`` their lines' gold change since the
        root (centigold, ``[k]`` int64; None: 0); the wave's ``chg`` (and ``dg``) are its children's (`_charge`).
        ``tax_parent`` (the hallway potion tax: module docs "The annealed hallway potion tax"; `_tax_root`, `_tax_kw`): the
        parents' ``(turn, hall)``; a child whose step's action is a potion verb from a ``hall`` parent pays ``-t``, and the
        wave's ``hall`` is its children's (in a fight, and the parent's ``hall`` where the parent was in one, else the room of
        the fight the child entered: the segment's first decision's). None: no tax (the wave's chain never pays it).
        ``key_parent`` (the key bonus: module docs "The annealed key and boss bonuses"; `_key_root`, `_key_kw`): the parents'
        key flags ``[k, 3]``; a child whose key is 1 where its parent's was 0 pays that key's ``k``, and the wave's ``keys``
        are its children's. None: no key paid (the bonus off, or the wave's chain never pays it). ``w_armed`` (a macro
        wave under ``macro_w_net``, required there: module docs "The second W at the one room close"): per row whether its
        line is armed after this step's action (`_line_armed` at the root's step, `_arm` at a ply); the rows the one room close
        closes on this wave (armed, at a map selection screen, the episode going on, no error: `_fork_close`'s rows exactly)
        go through the W network now, while the block holds them, and the wave's ``wz`` (after `_resolve`; absent when the
        wave has no such row) is their win logit, NaN at every other row; under ``macro_w_net_pass="call"`` their tables are
        kept for the walker's one pass instead (`_w_store_add`) and the wave's ``wz_kept`` is ``(those rows, the index of the
        first among the line set's stored rows)``. Under ``macro_ahead`` (module docs "The floors ahead close") ``w_floor``
        instead of ``w_armed``: per row its line's closing floor (the root's floor + M); the rows that close are those at a
        map selection screen whose floor is at least it (under either pass)."""
        k = len(parents)
        block = self._wave(k, g)
        blk = self._blocks[g]
        actions = actions.astype(np.int32)
        # A wave above `chunk` rows goes in chunks: the GPU pass of one (launched, not awaited)
        # runs while the pool expands or steps the next (its calls release the GIL). Each row's
        # child and observation are the same either way, and an in-place wave's chunks are the ones
        # the same wave of clones would have (the combat lines' passes see the batches of before).
        # A macro wave's chunk is `macro_chunk` (the runner's, or `MACRO_CHUNK_ROWS` without one; a synthetic
        # search built without the constructor has neither and keeps the runner's rule).
        mc = getattr(self, "macro_chunk", None) if wave[0] == "macro" else None
        chunk = self.chunk if mc is None else int(mc)
        step = chunk if split and 0 < chunk < k else k
        rows, small = self._rows_mode(wave)
        # The two chains (module docs): a macro wave's leaves take the macro stack's W and the
        # macro reward; a combat wave's leaf that left combat is weighed by c_w (`_resolve`).
        macro_wave = self.chains == "semi" and wave[0] == "macro"
        stack = getattr(self, "macro_stack", "macro") if macro_wave else None  # (None with the W tower: __init__)
        # When separate W/V networks replace the policy's own values on every leaf of a wave (win-probability
        # mode or macro_w_net without waypoint logging), a padded shared-stack policy only needs logits: skip
        # unused w_tower, critic heads, and combat/macro routed batch splits.
        mod = getattr(self.agent, "_orig_mod", self.agent)
        policy_only = (
            getattr(mod, "can_policy_only_padded", lambda: False)()
            and ((not macro_wave and self.combat_v_net is not None)
                 or (macro_wave and self.macro_w_net is not None and not self.macro_wp_log))
        )
        if policy_only:
            stack = "policy_only"
        rule = self.macro_rule if macro_wave else self.rule
        ids, logits, v, masks = [], [], [], []
        spans = [(lo, min(k, lo + step)) for lo in range(0, k, step)]

        def pool(lo: int, hi: int):
            # A chunk's rows go to its own rows of the wave's block (the chunks' rows never overlap).
            out = block if hi - lo == k else {name: arr[lo:hi] for name, arr in block.items()}
            if in_place:
                self.env.pool_step(parents[lo:hi], actions[lo:hi], out)
                return None
            return self.env.pool_expand(parents[lo:hi], actions[lo:hi], out)

        # ``pool_ahead`` (module docs "The pool one chunk ahead"): chunk i + 1's pool call runs on a
        # worker thread (it releases the GIL) while this thread launches chunk i's leaf pass. The pool
        # calls stay one after another in chunk order, and so do the passes: the same rows, slots and
        # batches.
        ahead = self.pool_ahead and len(spans) > 1
        nxt = None
        try:
            for i, (lo, hi) in enumerate(spans):
                got = pool(lo, hi) if nxt is None else self._pool_wait(nxt)
                nxt = None
                if not in_place:
                    ids.append(got)
                if ahead and i + 1 < len(spans):
                    nxt = self._pool_worker().submit(pool, *spans[i + 1])
                # The chunk's tables for the leaf pass: a whole wave as one host batch, one copy to the
                # device (speed track C3); a chunk of a wave as a table each.
                host, mode = blk.host(lo, hi, self._leaf_names), rows if hi - lo >= DEDUP_MIN_ROWS else small
                # The call of before where no stack is asked (a monkeypatch of the method with the old
                # signature, as the profile's tests make, still serves).
                lg, vv, m = self._leaf_forward_host(host, mode) if stack is None else self._leaf_forward_host(host, mode, stack)
                logits.append(lg)
                v.append(vv)
                masks.append(m)
        finally:
            if nxt is not None:  # a pass that raised: the worker's pool call ends before anything reuses the block
                futures_wait([nxt])
                err = nxt.exception()
                if err is not None:  # the pass's error propagates; the worker's would be lost without a word
                    logging.getLogger(__name__).error("the pool call ahead failed too: %r", err)
        ids = np.asarray(parents, dtype=np.uint32) if in_place else np.concatenate(ids)
        if self._async is not None and not in_place and wave[0] != "macro":  # the combat sets' new slots: released at the call's end
            self._combat_slots.append(ids)
        if len(logits) == 1:
            logits, v, obs = logits[0], v[0], {"mask": masks[0]}
        else:
            logits, v, obs = torch.cat(logits), torch.cat(v), {"mask": torch.cat(masks)}
        v = v.float().contiguous()
        term = block["terminated"][:k].astype(bool)
        trunc = block["truncated"][:k].astype(bool)
        if self.cap_terminal:  # --search-cap-terminal 1: a turn-cap or decision-cap cut is an end, not bootstrapped
            term = term | (trunc & np.isin(block["outcome"][:k], self.cap_codes))
        err = block["error_code"][:k] != 0
        events = block["events"][:k]
        done = term | trunc
        turn = block["scalars"][:k, self.col_turn].copy()
        # A cut child whose observation holds no decision (decision_kind TERMINAL: an UNIMPLEMENTED
        # truncation) has no value of its own (no head is trained on such a row): the parent's,
        # as the trainer bootstraps it (`ppo.final_bootstrap`).
        blank = trunc & ~term & (block["scalars"][:k, self.col_kind] == self.terminal_code)
        if rule is not None:  # (the floor refund at the children whose episode ended without a bootstrap: ``term``)
            r, h0n, paidn = rule.step(h0, paid, events, done.astype(np.float64), rule.enemy_hp(block["monsters"][:k]),
                                      block["ep_stats"][:k], terminal=term)
        else:
            r, h0n, paidn = events.astype(np.float32) @ self.w, h0, paid
        if getattr(self, "elite_bonus", 0.0):  # the annealed elite bonus (0: nothing read, the search of before)
            eb = self._elite_bonus_rows(events, block["scalars"][:k, self.col_act], macro_wave)
            if eb is not None:
                r = r + eb
        keys = None
        if getattr(self, "key_bonus", None) is not None or getattr(self, "boss_bonus", None) is not None:
            # The annealed key and boss bonuses (None: nothing read, the search of before)
            ms, keys = self._milestone_rows(block, k, done, key_parent, macro_wave)
            if ms is not None:
                r = r + ms
        if self.turn_cost > 0 and parent_turn is not None:  # the combat turn cost, as the trainer charges it
            passed = turns_passed(parent_turn.astype(np.int64), turn.astype(np.int64), done)
            r = r - self.turn_cost * passed
            if wave[0] != "macro":  # the combat lines' count (a fight_end macro line's fight under "step" pays it uncounted)
                self._turns_charged += int(passed.sum())
        hall = None
        if tax_parent is not None and getattr(self, "potion_tax", 0.0):  # the hallway potion tax, as the trainer charges it
            p_turn, p_hall = tax_parent
            taxed = p_hall & potion_actions(actions)
            if taxed.any():
                r = r - self.potion_tax * taxed
                self._tax_paid += int(taxed.sum())
            # The children's segment (`rewards.HallwayFights`' room rule): a fight goes on as its parent's; a fight entered
            # from out of combat takes the child's room.
            hall = (turn > 0) & np.where(p_turn > 0, p_hall, block["scalars"][:k, self.col_room] == self.room_hallway)
        chg = dg = None
        if self.charges is not None and not macro_wave:  # the combat charges, as the trainer pays them (`_charge`)
            if envs is None:
                raise RuntimeError("the combat charges price a combat wave's changes with their roots' price tables: pass envs")
            dr, chg, dg = self._charge(block, k, np.asarray(envs), parent_chg, turn, term, err, blank, parent_dg)
            if dr.any():
                r = r + dr
        # A combat line's leaf out of combat left it alive (a terminal's value is dropped, a blank's
        # and an error's replaced): its routed value is W, weighed by c_w (module docs; `_resolve`),
        # or (the combat exit term) priced C + W(y') - W(y°), y°'s W from one more macro pass.
        exiting = self.exit_snap is not None and not macro_wave
        # (``exit_c``, the constant alone: the rows that take C in `_resolve`; a search built without the constructor has none)
        left = (turn == 0) if self.chains == "semi" and not macro_wave and (self.c_w != 1.0 or exiting or getattr(self, "exit_c", False)) else None
        from sts_env.layout import END_TURN

        logits, mask = logits.float(), obs["mask"] != 0
        acts = masked_logits(logits, mask).argmax(-1).to(torch.int32)
        pending = [acts, v.view(torch.int32)]
        if exiting:
            if envs is None:
                raise RuntimeError("the combat exit term prices a combat wave's exits with their roots' snapshots: pass envs")
            cand = np.flatnonzero((turn == 0) & ~term & ~err & ~blank)  # the children that left combat alive
            before = None if exit_before is None else np.asarray(exit_before)[cand]
            ex = (block, cand, np.asarray(envs)[cand], small) + (() if before is None else (before,))
            out = self._exit_pass(*ex) if len(cand) else None
            if out is not None:  # W(y') - W(y°) per row: 0 where y° is y' (the term is then exactly C)
                d_sel, sel = out
                (sel_t,) = self._h2d(torch.long, sel)
                diff = torch.zeros_like(v)
                diff[sel_t] = d_sel
                pending.append(diff.view(torch.int32))
        wz_at = None
        if self.macro_w_net is not None and wave[0] == "macro":
            # The second W at the one room close (module docs of that name): the rows the one room close closes on this wave,
            # and they alone, through the W network (launched, not awaited: the logits come with the wave's values).
            ahead = self.macro_ahead is not None
            if (w_floor if ahead else w_armed) is None:
                raise RuntimeError("macro_w_net evaluates the rows the close rule closes: pass w_armed (each row's line's armed flag; "
                                   "under macro_ahead w_floor, its line's closing floor)")
            at_screen = map_select(turn, block["scalars"][:k, self.col_kind], block["mask"][:k], self._map_code)
            may = (block["scalars"][:k, self.col_floor] >= np.asarray(w_floor)) if ahead else np.asarray(w_armed, dtype=bool)
            w_rows = np.flatnonzero(at_screen & may & ~done & ~err)
            w_kept = None
            if len(w_rows) and self.macro_w_net_pass == "call":
                # One pass per call (module docs): the rows' tables kept for the walker's `_w_net_call`, no pass here.
                self._w_rows += len(w_rows)
                w_kept = (w_rows, self._w_store_add(block, k, w_rows, g))
            elif len(w_rows):
                self._w_rows += len(w_rows)
                (rows_t,) = self._h2d(torch.long, w_rows)
                wz = torch.full_like(v, float("nan"))
                wz[rows_t] = self._w_net_rows(block, k, w_rows)
                pending.append(wz.view(torch.int32))
                wz_at = len(pending) - 1
        w = _Wave(
            ids=ids, done=done, err=err, term=term, trunc=trunc, turn=turn,
            # The reward as float32: the rounding the copy to the device made before C2.
            r=np.asarray(r, dtype=np.float32), logits=logits, mask=mask, h0=h0n, paid=paidn,
            kind=block["scalars"][:k, self.col_kind].copy(), outcome=block["outcome"][:k].copy(),
            won=block["events"][:k, self.col_won] > 0, end_ok=block["mask"][:k, END_TURN] != 0,
            # The actions and the raw leaf values (their bits as int32) in one copy behind an event.
            _pending=self._d2h(torch.stack(pending)),
            _live=(~term).astype(np.float32), _blank=blank, _left=left, _vfb=v_fallback,
        )
        if wz_at is not None:
            w["_wz_at"] = wz_at  # (the W network's logits' row of the pending copy: `_resolve`)
        if self.macro_w_net is not None and wave[0] == "macro" and w_kept is not None:
            w["wz_kept"] = w_kept  # (``macro_w_net_pass="call"``: the wave's closing rows and their first index in the store)
        if chg is not None:
            w["chg"] = chg
            if dg is not None:
                w["dg"] = dg
        if hall is not None:
            w["hall"] = hall
        if keys is not None:
            w["keys"] = keys
        if exiting and self.exit_snap.auto_potions:  # the next wave's exit_before (`_exit_envs`)
            w["potions"] = block["potions"][:k].copy()
        # elite_boss: the rooms whose fights a line plays out; to_elite_boss: the rooms whose fight's end closes a line (every
        # macro wave: the root options' and the in-place plies', of every line set).
        if (self._rollout_rooms is not None or self._close_rooms is not None) and wave[0] == "macro":
            w["room"] = block["scalars"][:k, self.col_room].copy()
        if self.macro_fork and wave[0] == "macro":
            # The fork close (module docs "The fork close"): each row's act (a new act's first MAP node closes a line) and its map
            # choices, the legal actions beyond the potion verbs (a fork has at least two), read from the pool's own mask.
            w["act"] = block["scalars"][:k, self.col_act].copy()
            w["choices"] = (block["mask"][:k][:, self._counted] != 0).sum(-1).astype(np.int64)
        if (self._screen_close or self.macro_wp_log) and wave[0] == "macro":
            # The one room close and the waypoint log (module docs): the rows standing at a **map selection screen**, a MAP
            # decision out of combat that offers a map node (a legal CHOOSE_OPTION action, read from the pool's own mask of
            # the row); a done room's Proceed row, the kind MAP with CONFIRM alone, is none.
            w["select"] = map_select(turn, w["kind"], block["mask"][:k], self._map_code)  # (`rewards.map_select`: the trainer's rule too)
            if self.macro_ahead is not None or self.macro_wp_log:
                # The floors ahead close's test and the waypoint log's ``floor``: each row's floor (``scalars.floor``: the
                # game's floorNum).
                w["floor_at"] = block["scalars"][:k, self.col_floor].astype(np.int64)
        if self.macro_w_net is not None and not self.macro_wp_log and wave[0] == "macro":
            # The second W at the one room close: each row's episode end (`_line_ends`; the log's column, set below with it)
            w["heart"] = done & (block["ep_stats"][:k, self._col_heart] > 0)
        if self.combat_v_net is not None and wave[0] != "macro":
            # The win-probability mode of the combat search (module docs): each row's episode end, for the end rule (`_pw_close`)
            w["heart"] = done & (block["ep_stats"][:k, self._col_heart] > 0)
        if self.macro_wp_log and wave[0] == "macro":
            # The waypoint log (module docs "The waypoint log"): the wave's rows standing at a MAP decision with their episode
            # going on (every one is a row its line stands at: a macro wave steps open lines alone), and, with a sink, their
            # observation tables copied out of the block now (the next wave on this block overwrites it) under their ids,
            # the rows handed to the sink so far (from ``macro_wp_obs_base``). Each row's episode end too (the line record's
            # ``outcome`` and ``heart_killed``: a Heart kill and a keyless Act 3 end both close ``act_end``).
            wp_rows = np.flatnonzero(~done & ~err & (turn == 0) & (w["kind"] == self._map_code))
            w["wp_rows"] = wp_rows
            w["heart"] = done & (block["ep_stats"][:k, self._col_heart] > 0) if self._col_heart is not None else np.zeros(k, dtype=bool)
            if self.macro_wp_sink is not None and len(wp_rows):
                wp_ids = np.arange(self._wp_obs_n, self._wp_obs_n + len(wp_rows), dtype=np.int64)
                self._wp_obs_n += len(wp_rows)
                self.macro_wp_sink({name: block[name][:k][wp_rows] for name in self._wp_names},
                                   {"obs": wp_ids, "slot": ids[wp_rows].copy(), "row": wp_rows, "ply": int(wave[1])})
                w["wp_obs"] = wp_ids
        if not self.w_at_x0 and wave[0] == "macro" and getattr(rule, "floor_refund", False):
            # The floor refund's loss value of an x0-free macro line the ceiling cuts in a fight (`_to_combat_start_gen`).
            w["floor"] = block["scalars"][:k, self.col_floor].copy()
        w._resolver = self._resolve
        return w

    def _w_net_rows(self, block: dict[str, np.ndarray], k: int, rows: np.ndarray) -> torch.Tensor:
        """The W network's win logits (``macro_w_net``; module docs "The second W at the one room close") of the rows ``rows``
        of a wave of ``k`` rows in ``block``: their tables (the network's own, ``_w_names``) copied out of the block (pinned
        on the CUDA path), in passes of at most `W_NET_ROWS` rows; float32 ``[len(rows)]`` on the device, not awaited."""
        out = []
        with torch.no_grad():
            for lo in range(0, len(rows), W_NET_ROWS):
                r = rows[lo:lo + W_NET_ROWS]
                obs = {}
                for name in self._w_names:
                    t = torch.from_numpy(np.ascontiguousarray(block[name][:k][r]))  # (a copy: the block is reused)
                    obs[name] = (t.pin_memory() if self.pin else t).to(self.device, non_blocking=self.pin)
                z = self.macro_w_net(obs).float().reshape(-1)
                if z.shape[0] != len(r):
                    raise RuntimeError(f"macro_w_net returned {tuple(z.shape)} logits for {len(r)} rows: it must give one per row")
                out.append(z)
        return out[0] if len(out) == 1 else torch.cat(out)

    def _w_store_add(self, block: dict[str, np.ndarray], k: int, rows: np.ndarray, g: int = 0, combat_v: bool = False) -> int:
        """``macro_w_net_pass="call"`` (module docs "The second W at the one room close"): the tables of the rows ``rows`` of a
        wave of ``k`` rows in ``block`` (the W network's own, ``_w_names``) copied into line set ``g``'s store; returns the
        index of the first of them among the set's stored rows (the wave's ``wz_kept``; `_w_net_call` gives the logits in
        that order). ``combat_v`` (the win-probability mode of the combat search, module docs of that name): the V
        network's tables (``_cv_names``) into its own store (``_cv_store``: a combat line set's turn-boundary closes)."""
        store = (self._cv_store if combat_v else self._w_store).setdefault(g, {"n": 0, "tables": []})
        store["tables"].append({name: block[name][:k][rows] for name in (self._cv_names if combat_v else self._w_names)})  # (fancy indexing: copies)
        if "hashes" in block and "counts" in block:
            store.setdefault("hashes", []).append(block["hashes"][:k][rows])
            store.setdefault("counts", []).append(block["counts"][:k][rows])
        base = store["n"]
        store["n"] = base + len(rows)
        return base

    @staticmethod
    def _cpu_feat_of(agent):
        """Cached CPU copy of ``agent.featurizer`` (for eager CUDA passes with `cpu_featurizer=True`)."""
        feat = getattr(agent, "_cpu_featurizer_cache", None)
        if feat is None:
            from copy import deepcopy

            feat = deepcopy(agent.featurizer).to("cpu").eval()
            agent._cpu_featurizer_cache = feat
        return feat

    def _w_net_call(self, g: int = 0, combat_v: bool = False) -> np.ndarray:
        """``macro_w_net_pass="call"``: the W network's win logits of every row line set ``g`` stored (`_w_store_add`), in the
        order stored, float32 on the host, and the store emptied. The rows' identical copies are evaluated once
        (`sts_env._native.row_sizes` on the host when `hashes` are stored, else `graphs.row_groups` on the device),
        the distinct rows in passes of at most `W_NET_ROWS`; ``_w_distinct`` counts the rows run.
        ``combat_v`` (the win-probability mode of the combat search): the same pass of the V network (``combat_v_net``) over
        its own store (``_cv_store``), ``_cv_distinct`` the rows run. ``_w_ran[g]`` (the W network's passes alone) is the
        rows **this call** ran: line set ``g``'s own count, where ``_w_distinct`` sums every set's since its last reset."""
        from .encoding.graphs import group_index, row_groups

        store = (self._cv_store if combat_v else self._w_store).pop(g, None)
        if not store or not store["n"]:
            return np.zeros(0, dtype=np.float32)
        net, what = (self.combat_v_net, "combat_v_net") if combat_v else (self.macro_w_net, "macro_w_net")
        parts, names = store["tables"], self._cv_names if combat_v else self._w_names
        tabs = {name: parts[0][name] if len(parts) == 1 else np.concatenate([p[name] for p in parts]) for name in names}
        has_host_dedup = ("hashes" in store and "counts" in store and "scalars" in tabs
                          and all(n in self.schema.obs_tables for n in names))
        h_all = (store["hashes"][0] if len(store["hashes"]) == 1 else np.concatenate(store["hashes"])) if has_host_dedup else None
        c_all = (store["counts"][0] if len(store["counts"]) == 1 else np.concatenate(store["counts"])) if has_host_dedup else None
        t_idx = [self.schema.obs_tables.index(n) for n in names] if has_host_dedup else None
        from .wnet import WNet
        use_cpu_feat = self.cpu_featurizer and isinstance(net, WNet) and torch.device(self.device).type != "cpu"
        w_feat_cpu = self._cpu_feat_of(net.agent) if use_cpu_feat else None
        out, ran = [], 0
        with torch.no_grad():
            for lo in range(0, store["n"], W_NET_CALL_ROWS):
                hi = min(store["n"], lo + W_NET_CALL_ROWS)
                B = hi - lo
                inv = None
                if has_host_dedup and B > 1:
                    from sts_env._native import row_sizes

                    rs = row_sizes(
                        np.ascontiguousarray(c_all[lo:hi]),
                        np.ascontiguousarray(h_all[lo:hi]),
                        np.ascontiguousarray(tabs["scalars"][lo:hi]),
                        [], t_idx, [], 0, [], 0, 1, False, True, 0,
                    )
                    n = int(rs["distinct"])
                    if bool(rs["ok"]) and n < B:
                        sel_np = rs["order"][:n]
                        inv = torch.from_numpy(rs["inv"]).to(self.device, non_blocking=self.pin)
                        sub_tabs = {name: np.ascontiguousarray(tabs[name][lo:hi][sel_np]) for name in names}
                    else:
                        sub_tabs = {name: np.ascontiguousarray(tabs[name][lo:hi]) for name in names}
                    run = n if inv is not None else B
                    obs_src = {name: torch.from_numpy(sub_tabs[name]) for name in names}
                    if not use_cpu_feat:
                        obs_src = {name: (t.pin_memory() if self.pin else t).to(self.device, non_blocking=self.pin)
                                   for name, t in obs_src.items()}
                else:
                    obs_src = {}
                    for name in names:
                        t = torch.from_numpy(np.ascontiguousarray(tabs[name][lo:hi]))
                        obs_src[name] = (t.pin_memory() if self.pin else t).to(self.device, non_blocking=self.pin)
                    rep, is_rep, n, ok = row_groups(obs_src, names)
                    n, ok = torch.stack([n, ok.to(torch.long)]).tolist()
                    if ok and n < B:
                        sel, inv = group_index(rep, is_rep, n)
                        obs_src = {name: x.index_select(0, sel) for name, x in obs_src.items()}
                    run = n if inv is not None else B
                    if use_cpu_feat:
                        obs_src = {name: x.cpu() for name, x in obs_src.items()}
                ran += run
                if combat_v:
                    self._cv_distinct += run
                else:
                    self._w_distinct += run
                old_w_amp = getattr(net.agent, "amp", False) if isinstance(net, WNet) else None
                if old_w_amp is not None and self.amp_leaf:
                    net.agent.amp = True
                try:
                    if use_cpu_feat:
                        z = [net({name: x[a:a + W_NET_ROWS] for name, x in obs_src.items()}, feat=w_feat_cpu).float().reshape(-1)
                             for a in range(0, run, W_NET_ROWS)]
                    else:
                        z = [net({name: x[a:a + W_NET_ROWS] for name, x in obs_src.items()}).float().reshape(-1)
                             for a in range(0, run, W_NET_ROWS)]
                finally:
                    if old_w_amp is not None:
                        net.agent.amp = old_w_amp
                z = z[0] if len(z) == 1 else torch.cat(z)
                if z.shape[0] != run:
                    raise RuntimeError(f"{what} returned {tuple(z.shape)} logits for {run} rows: it must give one per row")
                out.append(z if inv is None else z.index_select(0, inv))
        if not combat_v and self._w_ran is not None:
            self._w_ran[g] = ran
        z = out[0] if len(out) == 1 else torch.cat(out)
        return z.cpu().numpy().astype(np.float32, copy=False)

    def _wc_keep(self, g: int, rows: np.ndarray, lines: np.ndarray) -> None:
        """``macro_world_check`` (module docs "The world check"): the rows ``rows`` of line set ``g``'s last wave, where the
        lines ``lines`` (the walker's line indices) closed, copied out of the wave's block (the next wave overwrites it): the
        tables of ``_wc_names``, ``ep_stats`` zeroed where the row did not end its episode (the pool writes it at an end
        alone)."""
        if len(rows) == 0:
            return
        tabs = self._blocks[g].np
        part = {name: tabs[name][rows] for name in self._wc_names}  # (fancy indexing: copies)
        if "ep_stats" in part:
            part["ep_stats"][(tabs["terminated"][rows] == 0) & (tabs["truncated"][rows] == 0)] = 0
        self._wc_store.setdefault(g, []).append((np.asarray(lines, dtype=np.int64).copy(), part))

    def _wc_note(self, g: int, lines: np.ndarray, ply: int, actions: np.ndarray | None = None) -> None:
        """``macro_world_check``: the trail of line set ``g`` for a miss's diagnosis (module docs "The world check"). Without
        ``actions``: the rows the lines ``lines`` stand at after wave ``ply`` (rows ``0..len(lines)`` of the wave's block), as
        one fingerprint each, a fold of the row's own ``hashes`` table (the engine's per-table hashes of the observation:
        equal fingerprints, equal rows). With ``actions``: the actions the lines take from their rows of wave ``ply``."""
        tr = self._wc_trail.setdefault(g, {"rows": [], "acts": []})
        lines = np.asarray(lines, dtype=np.int64).copy()
        if actions is not None:
            tr["acts"].append((lines, np.asarray(actions, dtype=np.int64).copy(), ply))
            return
        h = np.ascontiguousarray(self._blocks[g].np["hashes"][:len(lines)]).reshape(len(lines), -1).view(np.uint32).astype(np.uint64)
        tr["rows"].append((lines, (h * self._wc_w[:h.shape[1]]).sum(1, dtype=np.uint64), ply))

    @staticmethod
    def _wc_cause(tr: dict, ref: int, line: int) -> tuple[str, int, tuple]:
        """``macro_world_check``: why line ``line`` differs from its option's world-0 line ``ref``, from the line set's trail
        ``tr`` (`_wc_note`): ``("policy_flip", ply, (a0, a))`` when the two lines stood at identical rows through wave ``ply``
        and took different actions there (the policy's evaluation gave one row two argmaxes: its numerics, not the world);
        ``("world_read", ply, ())`` when the same actions led to different rows at wave ``ply`` (a read of the world: the
        miss proper); ``("close_differs", ply, (a0, a))`` when one line closed on a row the other played on from (-1: no
        action); ``("closing_row", -1, ())`` when every row and action of the trails agree (the closing rows differ in a
        table the fingerprint leaves out: the ring's). Only the first is no read of the world."""
        def of(parts, l):
            out = {}
            for lines, vals, ply in parts:
                at = np.flatnonzero(lines == l)
                if len(at):
                    out[ply] = int(vals[at[0]])
            return out

        r0, r1, a0, a1 = of(tr["rows"], ref), of(tr["rows"], line), of(tr["acts"], ref), of(tr["acts"], line)
        for ply in range(max(len(r0), len(r1)) + 1):
            if r0.get(ply) != r1.get(ply):
                return "world_read", ply, ()
            x0, x1 = a0.get(ply), a1.get(ply)
            if x0 != x1:
                return ("policy_flip" if x0 is not None and x1 is not None else "close_differs"), ply, (-1 if x0 is None else x0, -1 if x1 is None else x1)
        return "closing_row", -1, ()

    def _wc_result(self, su: dict, g: int, length: np.ndarray, reason: np.ndarray, sig_root: np.ndarray, sig_close: np.ndarray,
                   det_root: np.ndarray, det_close: np.ndarray) -> tuple[dict, dict[str, float]]:
        """``macro_world_check`` (module docs "The world check"): the per-option record of a closed line set and its counts.
        ``su`` is `_macro_setup`'s dict (the line table option-major, an option's worlds ascending and contiguous), ``length``
        and ``reason`` the lines' plies and closes, ``sig_root``/``sig_close`` uint64 ``[L, 2]`` the signatures of each line's
        root slot and of its own slot at its close, ``det_root``/``det_close`` their components ``[L, fields]``; the closing
        rows are line set ``g``'s kept ones (`_wc_keep`), popped here."""
        lo, k_opt, j, a = su["lo"], su["k_opt"], su["j"], su["a"]
        n_lines = len(lo)
        parts = self._wc_store.pop(g, [])
        at = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, dtype=np.int64)
        if len(at) != n_lines or not np.array_equal(np.sort(at), np.arange(n_lines)):
            raise RuntimeError(f"macro_world_check kept {len(at)} closing rows for {n_lines} lines: every line closes on exactly one row")
        order = np.argsort(at, kind="stable")
        first = np.cumsum(k_opt) - k_opt  # each option's world-0 line
        ref = first[lo]  # each line's option's world-0 line
        unchanged = (sig_close == sig_root).all(1)
        same = (length == length[ref]) & (reason == reason[ref])
        first_tab = np.full(n_lines, -1, dtype=np.int64)
        tables = {}
        for t, name in enumerate(self._wc_names):
            x = np.concatenate([p[1][name] for p in parts])[order]
            tables[name] = x
            neq = (x != x[ref]).reshape(n_lines, -1).any(1)
            first_tab[neq & (first_tab < 0)] = t
            same &= ~neq
        flagged = np.logical_and.reduceat(unchanged, first)
        flagged0 = unchanged[first]
        identical = np.logical_and.reduceat(same, first)
        rows = np.add.reduceat(length, first)
        moved = np.logical_or.reduceat(det_close != det_root, first, axis=0)
        misses = []
        tr = self._wc_trail.pop(g, {"rows": [], "acts": []})
        n_read = n_flip = 0
        for o in np.flatnonzero(flagged & ~identical):  # (the bar is no world_read: a read of the world the signature did not see)
            ls = first[o] + np.flatnonzero(~same[first[o]:first[o] + k_opt[o]])
            line = int(ls[0])
            rec = {"option": int(o), "env": int(su["envs"][j[o]]), "action": int(a[o]), "world": int(su["lk"][line]),
                   "plies": (int(length[ref[line]]), int(length[line])), "reason": (int(reason[ref[line]]), int(reason[line])),
                   "worlds_differing": [int(su["lk"][l]) for l in ls], "table": None, "element": -1, "values": None}
            if first_tab[line] >= 0:
                name = self._wc_names[first_tab[line]]
                x0, x1 = tables[name][ref[line]].reshape(-1), tables[name][line].reshape(-1)
                e = int(np.flatnonzero(x0 != x1)[0])
                rec.update(table=name, element=e, values=(int(x0[e]), int(x1[e])), shape=tuple(tables[name].shape[1:]))
            # Why each differing world differs (`_wc_cause`): the option is a read of the world if any of them is.
            causes = [self._wc_cause(tr, int(first[o]), int(l)) for l in ls]
            read = [c for c in causes if c[0] != "policy_flip"]
            cause = read[0] if read else causes[0]
            rec.update(cause=cause[0], cause_ply=cause[1], cause_actions=cause[2],
                       causes={c: sum(1 for x in causes if x[0] == c) for c in sorted({x[0] for x in causes})})
            n_read += bool(read)
            n_flip += not read
            misses.append(rec)
        out = {"env": su["envs"][j], "action": a, "kind": su["kinds"][j], "worlds": k_opt, "rows": rows, "flagged": flagged,
               "flagged0": flagged0, "identical": identical, "moved": moved, "fields": list(self.env.world_sig_fields),
               "tables": list(self._wc_names), "misses": misses, "line_unchanged": unchanged, "line_same": same}
        saved = rows[flagged] * (k_opt[flagged] - 1) / np.maximum(k_opt[flagged], 1)
        stats = {"macro/wc_options": float(len(k_opt)), "macro/wc_flagged": float(flagged.sum()),
                 "macro/wc_flagged0": float(flagged0.sum()), "macro/wc_identical": float(identical.sum()),
                 "macro/wc_flagged_identical": float((flagged & identical).sum()), "macro/wc_miss": float((flagged & ~identical).sum()),
                 "macro/wc_miss_read": float(n_read), "macro/wc_miss_flip": float(n_flip),
                 "macro/wc_rows": float(rows.sum()), "macro/wc_rows_flagged": float(rows[flagged].sum()),
                 "macro/wc_rows_saved": float(saved.sum())}
        return out, stats

    def _exit_envs(self, envs: np.ndarray, before=None) -> dict:
        """`_expand`'s ``envs`` keyword for a combat wave: the rows' root envs under the combat exit
        term, nothing otherwise (the call of before, which an override of `_expand` with the old
        signature still serves); under the env's reward-potion rule also ``exit_before``, the parents'
        ``potions`` tables (``before``: a wave's ``(w, idx)`` or the rows' table; the y° of before without them)."""
        if self.exit_snap is None:
            return {}
        if not self.exit_snap.auto_potions or before is None:
            return {"envs": envs}
        if isinstance(before, tuple):
            w, idx = before
            if "potions" not in w:
                return {"envs": envs}
            before = w["potions"][idx]
        return {"envs": envs, "exit_before": before}

    def _chg_kw(self, w: dict, idx: np.ndarray) -> dict:
        """`_expand`'s ``parent_chg`` keyword for a wave whose parents are rows ``idx`` of wave ``w`` (the combat charges:
        their in-line charge so far; under the gold item ``parent_dg`` too, their lines' gold change), nothing otherwise (the
        call of before)."""
        if self.charges is None:
            return {}
        kw = {"parent_chg": w["chg"][idx]}
        if "dg" in w:
            kw["parent_dg"] = w["dg"][idx]
        return kw

    def _charge(self, block: dict[str, np.ndarray], k: int, envs: np.ndarray, parent_chg: np.ndarray | None, turn: np.ndarray,
                term: np.ndarray, err: np.ndarray, blank: np.ndarray, parent_dg: np.ndarray | None = None):
        """The combat charges of a combat wave's ``k`` children (module docs "The combat charges"), from their roots'
        state (``envs``: the fight charged or not, its potion ids ``P_root``, its slots' removal prices, the per-unit gold
        and max-HP prices, its max HP, its ``charged``): a child still in its fight (its own combat row; not terminal,
        errored or blank) is charged ``chg = sum_i price[i]`` over the root's held slots whose potion is gone or replaced,
        plus ``price_gold * D_gold`` (its line's gold events since the root: ``parent_dg`` plus the step's) plus
        ``price_max_hp * (max_hp - max_hp_root)``, the items charged alone, its step paying ``chg - parent_chg``; a child
        that ended the fight (a terminal, or out of combat: the exit) pays ``-(charged_root + parent_chg)`` (the potential
        back to 0, the trainer's rule; the exit term prices the changes there); an errored or blank child pays nothing.
        Returns the steps' charges and the children's ``chg`` (the parents' where not in the fight), float32 ``[k]`` each,
        and under the gold item the children's ``dg`` (centigold int64 ``[k]``; the parents' where not in the fight), else
        None. Counts into ``_charge_stats``."""
        tr = self.charges
        st = tr.state(envs)
        act, pot, price, phi = st["active"], st["pot"], st["price"], st["charged"]
        if tr.pot_on:
            ids = block["potions"][:k, :, self.col_pid]
            gone = (pot != 0) & (ids != pot)
            line = np.where(gone, price, np.float32(0.0)).sum(1, dtype=np.float32)
        else:
            line = np.zeros(k, dtype=np.float32)
        par = np.zeros(k, dtype=np.float32) if parent_chg is None else np.asarray(parent_chg, dtype=np.float32)
        ok = act & ~err & ~blank
        stay = ok & (turn > 0) & ~term
        end = ok & (term | (turn == 0))
        dg = None
        if tr.gold_on:  # the line's gold: the events of its steps since the root (centigold), at the per-unit price
            ev = block["events"][:k]
            c_esc, c_room, c_gain = self.col_gold_ev
            pdg = np.zeros(k, dtype=np.int64) if parent_dg is None else np.asarray(parent_dg, dtype=np.int64)
            dg = pdg + 100 * (ev[:, c_gain].astype(np.int64) - ev[:, c_esc].astype(np.int64)) - ev[:, c_room].astype(np.int64)
            line = (line + st["price_gold"] * (dg.astype(np.float32) / np.float32(100.0))).astype(np.float32)
            dg = np.where(stay, dg, pdg)
        if tr.mh_on:  # the line's max HP against its root's, at the per-unit price
            dmh = block["scalars"][:k, self.col_max_hp].astype(np.int64) - st["max_hp"]
            line = (line + st["price_max_hp"] * dmh.astype(np.float32)).astype(np.float32)
        dr = np.where(stay, line - par, np.where(end, -(phi + par), np.float32(0.0))).astype(np.float32)
        cs = self._charge_stats
        cs["charges/line_steps"] = cs.get("charges/line_steps", 0.0) + float((stay & (dr != 0)).sum())
        cs["charges/line_sum"] = cs.get("charges/line_sum", 0.0) + float(dr[stay].sum(dtype=np.float64))
        cs["charges/ends"] = cs.get("charges/ends", 0.0) + float((end & (dr != 0)).sum())
        cs["charges/end_sum"] = cs.get("charges/end_sum", 0.0) + float(dr[end].sum(dtype=np.float64))
        return dr, np.where(stay, line, par).astype(np.float32), dg

    def _exit_pass(self, block: dict[str, np.ndarray], cand: np.ndarray, envs: np.ndarray, mode: str | None, before=None):
        """The combat exit term's pass over a combat wave's children ``cand`` that left their fight
        alive (module docs "The combat exit term"): y° from each row and its root env's pre-fight
        snapshot (`combat_exit.ExitSnapshots.ycirc`), and the rows whose y° differs from y' evaluated
        through the macro stack **with their y'** in one batch (``[y'; y°]``), in float32 whatever
        ``amp_leaf`` (the trainer's W(y') and W(y°) are float32 passes: the difference then carries no
        bfloat16 rounding nor the leaf pass's batch composition), launched without waiting (a pinned
        host batch, `_leaf_forward_host`). Returns ``(W(y') - W(y°) on the device, float32, those
        rows' positions in the wave)``, or None when no row's y° differs. ``before``: the rows' parents'
        ``potions`` (the env's reward-potion rule: `combat_exit.ExitSnapshots.ycirc`). Counts into
        ``_exit_stats``."""
        snaps = self.exit_snap
        rows = {k: block[k][cand] for k in snaps.needs}
        snap, has = snaps.current(envs)
        mod, changed = snaps.ycirc(rows, snap, has) if before is None else snaps.ycirc(rows, snap, has, before)
        st = self._exit_stats
        st["exit/priced"] = st.get("exit/priced", 0.0) + float(len(cand))
        st["exit/no_snapshot"] = st.get("exit/no_snapshot", 0.0) + float((~has).sum())
        st["exit/pass_rows"] = st.get("exit/pass_rows", 0.0) + float(changed.sum())
        if not changed.any():
            return None
        sel = cand[changed]
        n = len(sel)
        if self.exit_w is not None:  # the separate W (module docs "The separate W in the combat exit term"): no policy pass
            return self._exit_pass_sep(block, sel, mod, changed), sel
        host = {}
        for name in self.names:
            y = block[name][sel]
            t = torch.empty((2 * n, *y.shape[1:]), dtype=TORCH_DTYPE[y.dtype], pin_memory=self.pin)
            t.numpy()[:n] = y
            t.numpy()[n:] = mod[name][changed] if name in mod else y
            host[name] = t
        amp, self.amp_leaf = self.amp_leaf, False  # float32: the trainer's precision (docs above)
        try:
            _, w2, _ = self._leaf_forward_host(host, mode, "macro")
        finally:
            self.amp_leaf = amp
        w2 = w2.float()
        return w2[:n] - w2[n:], sel

    def _exit_pass_sep(self, block: dict[str, np.ndarray], sel: np.ndarray, mod: dict[str, np.ndarray], changed: np.ndarray) -> torch.Tensor:
        """`_exit_pass` under the separate W (``combat_exit_w_net``; module docs "The separate W in the combat exit term"): the
        rows ``sel`` of the wave's block (y') beside their y° (``mod``'s tables at the rows ``changed`` of the candidates; the
        others y''s) through `wnet.ScaledW` in one batch ``[y'; y°]`` (its tables alone, passes of at most `W_NET_ROWS` rows),
        float32: ``scale * sigmoid(z(y')) - scale * sigmoid(z(y°))`` on the device ``[len(sel)]``. ``exit/w_net_rows`` counts
        the rows passed (twice the exits)."""
        n = len(sel)
        both = {}
        for name in self._xw_names:
            y = block[name][sel]
            t = np.empty((2 * n, *y.shape[1:]), dtype=y.dtype)
            t[:n] = y
            t[n:] = mod[name][changed] if name in mod else y
            both[name] = t
        out = []
        for lo in range(0, 2 * n, W_NET_ROWS):
            obs = {}
            for name, t in both.items():
                x = torch.from_numpy(np.ascontiguousarray(t[lo:lo + W_NET_ROWS]))
                obs[name] = (x.pin_memory() if self.pin else x).to(self.device, non_blocking=self.pin)
            w = self.exit_w(obs)
            if w.shape[0] != obs[self._xw_names[0]].shape[0]:
                raise RuntimeError(f"combat_exit_w_net returned {tuple(w.shape)} values for {obs[self._xw_names[0]].shape[0]} rows: "
                                   "it must give one per row")
            out.append(w)
        w2 = (out[0] if len(out) == 1 else torch.cat(out)).float()
        st = self._exit_stats
        st["exit/w_net_rows"] = st.get("exit/w_net_rows", 0.0) + float(2 * n)
        return w2[:n] - w2[n:]

    def _resolve(self, w: _Wave) -> _Wave:
        """A wave's values on the host (speed track C2): waits for its leaf pass (the profile's
        ``actions`` site; once per wave), then, in numpy float32 and in the order the device ran
        them before (two separately rounded IEEE operations for ``a + b * c``, Python scalars weak),
        ``v`` (``c_w`` where a combat leaf left combat, the parent's value where the child is
        blank), ``q = r + gamma * live * v`` (the parent's value where the child errored) and the
        actions ``_acts``."""
        if "_pending" not in w:
            return w
        host, ev = w.pop("_pending")
        if ev is not None:
            if self.prof is None:
                ev.synchronize()
            else:
                self.prof.wait_event("actions", ev)
        pair = host.numpy()
        acts, v = pair[0].copy(), pair[1].view(np.float32).copy()
        if w["_left"] is not None and self.exit_snap is not None:  # the combat exit term: C + (W(y') - W(y°))
            diff = pair[2].view(np.float32) if pair.shape[0] > 2 else np.zeros_like(v)
            v = np.where(w["_left"], np.float32(self.exit_const) + diff, v)
        elif w["_left"] is not None and getattr(self, "exit_c", False):  # the constant alone: C, the leaf's W not read
            v = np.where(w["_left"], np.float32(self.exit_const), v)
        elif w["_left"] is not None:
            v = np.where(w["_left"], self.c_w * v, v)
        blank, err = w["_blank"], w["err"]
        fb = self._fallback(w["_vfb"]) if blank.any() or err.any() else None
        if blank.any():
            v = np.where(blank, fb, v)
        q = w["r"] + self.gamma * w["_live"] * v
        if err.any():  # an ENGINE_ERROR child says nothing: the parent's own value
            q = np.where(err, fb, q)
        w["v"], w["q"], w["_acts"] = v, q, acts
        if "_wz_at" in w:  # the second W at the one room close: the W network's logits at the wave's closing rows (NaN elsewhere)
            w["wz"] = pair[w.pop("_wz_at")].view(np.float32).copy()
        w._resolver = None
        return w

    def _fallback(self, spec) -> np.ndarray:
        """A wave's parent values (`_expand`'s ``v_fallback``) as numpy float32."""
        if isinstance(spec, tuple):
            return self._root_values()[spec[1]]  # ("root", envs): the roots' values of the call
        if isinstance(spec, torch.Tensor):
            return spec.detach().float().cpu().numpy()
        return np.asarray(spec, dtype=np.float32)

    def _roots(self, v_root: torch.Tensor) -> None:
        """The call's roots' values, copied to the host behind an event (speed track C2): the
        fallback of the roots' errored and blank children. The roots' pass runs before any leaf
        pass, so a wave's wait covers it (`_root_values`)."""
        self._vroot = self._d2h(v_root.detach().float().contiguous())
        self._vroot_np = None

    def _root_logits_d2h(self, ml: torch.Tensor) -> None:
        """The call's masked logits copied to the host behind an event, as the roots' values are (`_roots`), when an
        adaptive expansion is on (``_needs_logits``): the improved score's prior per root action for the expansion's rules
        (`combat_k_fire`; its "score" pair and the would-fire diagnostics). The roots' pass ran before the call, so a wave's
        wait covers the copy (`_root_logits`); nothing is copied otherwise."""
        self._ml_host = (ml, *self._d2h(ml.detach().float().contiguous())) if self._needs_logits else None
        self._ml_np = None

    def _root_logits(self, ml: torch.Tensor) -> np.ndarray:
        """The call's masked logits ``ml`` ``[N, 256]`` on the host as float32 (`_root_logits_d2h`): a wait at the
        ``roots_ml`` site, never a real one once a wave of the call was waited for; a blocking copy when the call did not
        start the copy (a line generator run alone)."""
        h = self._ml_host
        if h is None or h[0] is not ml:  # not started by this call (or another call's): a blocking copy
            self._sync("roots_ml")
            self._ml_host = h = (ml, ml.detach().float().cpu(), None)
            self._ml_np = None
        if self._ml_np is None:
            _, host, ev = h
            if ev is not None:
                if self.prof is None:
                    ev.synchronize()
                else:
                    self.prof.wait_event("roots_ml", ev)
            self._ml_np = host.numpy()
        return self._ml_np

    def _root_values(self) -> np.ndarray:
        """The roots' values of the call (`_roots`) on the host: a wait at the ``roots_v`` site
        (never a real one once a wave of the call was waited for)."""
        if self._vroot_np is None:
            if self._vroot is None:
                raise RuntimeError("the roots' values are set by `improve` (`_roots`) before any line's fallback reads them")
            host, ev = self._vroot
            if ev is not None:
                if self.prof is None:
                    ev.synchronize()
                else:
                    self.prof.wait_event("roots_v", ev)
            self._vroot_np = host.numpy().copy()
        return self._vroot_np

    def _dev(self, w: _Wave, key: str) -> torch.Tensor:
        """A wave's host values ``key`` (``v``, ``q``, ``r``) on the device (the second ply's use),
        copied once."""
        name = "_t_" + key
        if name not in w:
            (w[name],) = self._h2d(torch.float32, w[key])
        return w[name]

    def _d2h(self, x: torch.Tensor):
        """``x`` copied to the host without waiting: (pinned tensor, CUDA event) for `_resolve`."""
        if not (self.pin and x.is_cuda):
            return x.cpu(), None
        host = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
        host.copy_(x, non_blocking=True)
        ev = torch.cuda.Event()
        # On the tensor's own device's stream: a bare ``record()`` takes the process's current device's, so a search on
        # ``cuda:N`` (N not the current device) would be read before its copy landed (the review of 2026-11-11; play time
        # pins since then: `search_policy`).
        ev.record(torch.cuda.current_stream(x.device))
        return host, ev

    def _actions(self, w: _Wave) -> np.ndarray:
        """A wave's actions on the host: the one wait for that wave's leaf pass, which brings the
        wave's values too (`_resolve`)."""
        return self._resolve(w)["_acts"]

    def _sync(self, site: str) -> None:
        """Under the profile, the wait of the implicit sync that follows, timed (`profiling`)."""
        if self.prof is not None:
            self.prof.sync(site)

    def _rows_mode(self, wave: tuple[str, int]) -> tuple[str | None, str | None]:
        """What the leaf passes of ``wave`` do with their identical rows: "dedup" (evaluated
        once, ``dedup``), "count" (counted for the profile) or None, for a pass of at least
        `DEDUP_MIN_ROWS` rows and for a smaller one (never "dedup"); also tells the profile whose
        passes come."""
        kind = wave[0]
        prof = self.prof
        if prof is not None:
            prof.tag, prof.ply = wave
        small = "count" if prof is not None and prof.counts_rows(kind) else None
        if self.dedup == 2 or (self.dedup == 1 and kind == "macro"):
            return "dedup", small
        return small, small

    def _options(self, legal_np: np.ndarray):
        """The expanded (root, action) pairs, every legal option of every root, root-major, actions ascending, on the host
        and the device: from the host's mask ``legal_np`` (no wait for the GPU)."""
        j, a = np.nonzero(legal_np)
        j_t, a_t = self._h2d(torch.long, j, a)
        return j, a, j_t, a_t

    def _to_dev(self, x: np.ndarray) -> torch.Tensor:
        """A numpy array on the device, copied from pinned memory without waiting for the GPU's
        queue: ``torch.from_numpy(x).to(device)`` from pageable memory synchronizes the stream
        first (PyTorch's blocking copy is a copy plus a stream sync), so the search's set-ups
        would wait for the leaf passes already queued. The same values either way."""
        t = torch.from_numpy(np.ascontiguousarray(x))
        if not self.pin:
            return t.to(self.device)
        buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        buf.copy_(t)
        return buf.to(self.device, non_blocking=True)

    def _h2d(self, dtype: torch.dtype, *arrays: np.ndarray) -> list[torch.Tensor]:
        """numpy vectors of one length on the device as ``dtype``, in one copy from pinned memory
        (asynchronous: no wait for the GPU's queue, as a copy from pageable memory makes)."""
        n = len(arrays[0])
        buf = torch.empty((len(arrays), n), dtype=dtype, pin_memory=self.pin)
        host = buf.numpy()
        for i, a in enumerate(arrays):
            host[i] = a
        return list(buf.to(self.device, non_blocking=self.pin).unbind(0))

    def _pool_worker(self) -> ThreadPoolExecutor:
        """The one worker thread of ``pool_ahead`` (module docs "The pool one chunk ahead"), made on
        first use: one thread, so the pool's calls run one after another in the order submitted."""
        if self._ahead_exec is None:
            self._ahead_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="search-pool")
        return self._ahead_exec

    def _pool_wait(self, fut):
        """The next chunk's pool call, waited for (``pool_ahead``): its result (the children's ids,
        or None in place), its error raised here."""
        return fut.result()

    def _leaf_forward_host(
        self, host: dict[str, torch.Tensor], rows: str | None = None, stack: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The agent on leaves in (pinned) host memory: ``(logits, value, mask on the device)``.
        Under the jagged layout the copy and the token count go on a side stream
        (`graphs.StaticRunner.from_host`), so this pass does not wait for another line set's.
        ``rows`` (`_rows_mode`): "dedup" evaluates each distinct row once and scatters its
        outputs to its copies, "count" counts them for the profile (`graphs.row_groups`).
        ``stack``: the two stacks' routing of the value (None routed; "macro": the macro lines'
        leaves under ``chains="semi"``)."""
        mod = getattr(self.agent, "_orig_mod", self.agent)
        with _line(mod):  # ``--gauntlet-options roots``: a line's pass prices no option (`TransformerAgent.gauntlet_line`)
            runner = getattr(mod, "static", None)
            if self.pin and runner is not None and getattr(mod, "layout", "") == "jagged" and runner.takes_host(host):
                old = mod.amp
                mod.amp = old or self.amp_leaf
                try:
                    return runner.from_host(host, rows, stack)
                finally:
                    mod.amp = old
            # Fast eager/padded host path: deduplicate rows on CPU using the env's Rust `hashes` table
            # (`sts_env._native.row_sizes`: zero GPU sync, zero duplicate H2D/featurizer work) and run
            # policy-only passes with optional CPU featurizer when separate W/V nets replace leaf values.
            B = int(host["mask"].shape[0])
            policy_only = stack == "policy_only"
            use_host_dedup = (rows == "dedup" and B >= DEDUP_MIN_ROWS and "hashes" in host and "counts" in host
                              and "scalars" in host and len(self._dedup_table_idx) == len(self.names)
                              and self.prof is None)
            inv_dev = None
            sel_cpu = None
            if use_host_dedup:
                from sts_env._native import row_sizes

                rs = row_sizes(
                    np.ascontiguousarray(host["counts"].numpy()),
                    np.ascontiguousarray(host["hashes"].numpy()),
                    np.ascontiguousarray(host["scalars"].numpy()),
                    [], self._dedup_table_idx, [], 0, [], 0, 1, False, True, 0,
                )
                n_dist = int(rs["distinct"])
                if bool(rs["ok"]) and n_dist < B:
                    sel_cpu = torch.from_numpy(rs["order"][:n_dist])
                    inv_dev = torch.from_numpy(rs["inv"]).to(self.device, non_blocking=self.pin)

            if policy_only and self.prof is None:
                mask_dev = host["mask"].to(self.device, non_blocking=self.pin)
                use_cpu_feat = self.cpu_featurizer and torch.device(self.device).type != "cpu"
                if use_cpu_feat:
                    obs_in = ({name: host[name].index_select(0, sel_cpu) for name in self.names}
                              if sel_cpu is not None else {name: host[name] for name in self.names})
                    feat_cpu = self._cpu_feat_of(mod)
                else:
                    obs_in = ({name: host[name].index_select(0, sel_cpu).to(self.device, non_blocking=self.pin) for name in self.names}
                              if sel_cpu is not None else {name: host[name].to(self.device, non_blocking=self.pin) for name in self.names})
                    feat_cpu = None
                old_amp = getattr(mod, "amp", False)
                if self.amp_leaf and hasattr(mod, "amp"):
                    mod.amp = True
                try:
                    logits = mod.policy_logits_padded(obs_in, feat=feat_cpu)
                finally:
                    if hasattr(mod, "amp"):
                        mod.amp = old_amp
                if inv_dev is not None:
                    logits = logits.index_select(0, inv_dev)
                v = logits.new_zeros(B, dtype=torch.float32)
                return logits, v, mask_dev

            if policy_only:
                stack = "combat"
            if inv_dev is not None:
                mask_dev = host["mask"].to(self.device, non_blocking=self.pin)
                obs_u = {name: host[name].index_select(0, sel_cpu).to(self.device, non_blocking=self.pin) for name in self.names}
                logits, v = self._leaf_forward(obs_u, stack)
                return logits.index_select(0, inv_dev), v.index_select(0, inv_dev), mask_dev

            # The agent's tables alone: the env's derived tables (`_leaf_names`) are the runner's host path's.
            obs = {name: t.to(self.device, non_blocking=self.pin) for name, t in host.items() if name in self.names}
            if (rows is None or use_host_dedup) and self.prof is None:
                logits, v = self._leaf_forward(obs, stack)
                return logits, v, obs["mask"]
            return self._leaf_forward_rows(obs, rows, stack)

    def _leaf_forward_rows(self, obs: dict[str, torch.Tensor], rows: str | None, stack: str | None = None):
        """`_leaf_forward_host` off the runner's host path (the CPU, an uncompiled agent) with
        ``rows`` or the profile: the distinct rows found with one more host sync, and the pass
        recorded here with them (the agent's runner, if any, does not record it)."""
        from .encoding.graphs import group_index, row_groups

        B = obs["mask"].shape[0]
        distinct = None
        if rows is not None:
            rep, is_rep, n, ok = row_groups(obs, list(obs))
            n, ok = torch.stack([n, ok.to(torch.long)]).tolist()
            distinct = (n, bool(ok))
        deduped = rows == "dedup" and distinct[1] and distinct[0] < B
        mod = getattr(self.agent, "_orig_mod", self.agent)
        runner = getattr(mod, "static", None)
        prof = self.prof
        # The pass is recorded here, with its distinct rows: the runner's own record is off for it.
        saved = None if runner is None else runner.profile
        if runner is not None:
            runner.profile = None
        ev = prof.begin_pass() if prof is not None else None
        try:
            if deduped:
                sel, inv = group_index(rep, is_rep, distinct[0])
                logits, v = self._leaf_forward({k: x.index_select(0, sel) for k, x in obs.items()}, stack)
                logits, v = logits.index_select(0, inv), v.index_select(0, inv)
            else:
                logits, v = self._leaf_forward(obs, stack)
        finally:
            if runner is not None:
                runner.profile = saved
        if prof is not None:
            lengths = getattr(mod, "last_lengths", None)
            run = int(lengths.sum()) if lengths is not None else 0
            tokens = int(lengths.index_select(0, inv).sum()) if deduped and lengths is not None else run
            n_run = distinct[0] if deduped else B
            prof.end_pass(ev, B, tokens, (False, n_run, run, 0), None if distinct is None else (*distinct, run), deduped)
        return logits, v, obs["mask"]

    def _leaf_forward(self, obs: dict[str, torch.Tensor], stack: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The agent on the leaves' observations, in bfloat16 under ``amp_leaf`` (module docs);
        ``stack`` as `_leaf_forward_host` (None: the call of before, so an agent without the
        kwarg, the MLP, serves)."""
        run0 = (lambda: self.agent(obs)) if stack is None else (lambda: self.agent(obs, stack=stack))

        def run():
            with _line(getattr(self.agent, "_orig_mod", self.agent)):  # every leaf is a line's (`_leaf_forward_host`)
                return run0()

        if not self.amp_leaf:
            return run()
        mod = getattr(self.agent, "_orig_mod", self.agent)  # through torch.compile's wrapper
        if hasattr(mod, "amp"):  # the transformer: its heads wrap the trunk in their own autocast
            old = mod.amp
            mod.amp = True
            try:
                return run()
            finally:
                mod.amp = old
        with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
            return run()

    @staticmethod
    def _left_combat(turn: np.ndarray, root_turn: np.ndarray) -> np.ndarray:
        """Which children left their root's combat (module docs): ``scalars.turn`` is 0 out of
        combat, at least 1 at every decision in one."""
        return (turn == 0) & (root_turn > 0)

    def _to_boundary(self, ring, slot, par, act, w1):
        """`_to_boundary_gen` run to its end."""
        return _run(self._to_boundary_gen(ring, slot, par, act, w1))

    def _to_boundary_gen(self, ring, slot, par, act, w1, g: int = 0, turns: int | None = None, max_plies: int | None = None,
                         root_ids: np.ndarray | None = None, root_det: np.ndarray | None = None):
        """Follows every live wave-1 line (line ``l``: root action ``act[l]`` of env ``par[l]``, on
        whatever world ``w1`` expanded it) with the policy's argmax until the turn boundary (N turns
        ahead: ``horizon_turns``, or ``turns`` when given) or the combat's end (module docs). Returns (plies expanded, leaves
        at the boundary by the turn
        counter or the combat's end, forced boundaries, lines closed at the combat's end, the
        lines' q (numpy float32 ``[L]``)). ``max_plies`` (None: ``self.max_plies``) is the set's ply bound (the hard class's
        own: module docs "The combat search by room"). The lines' bookkeeping is numpy (its inputs are the
        pool's rows and the waves' values, which come with the actions: speed track C2); a ply
        waits for the GPU once, for its parent wave's actions and values, and a line closed by a
        ply is valued when that ply's values arrive (the next ply's wait, or the end's). A
        generator: it yields after each ply's leaves are launched (`_interleave`); ``g`` is its
        line set. Under ``combat_v_net`` (module docs "The win-probability mode of the combat search") the lines are the
        same up to the ply bound and the returned q are their **win probabilities** (float32, NaN where a line has no
        value): a line still open at the bound plays on, each further ply as the bound's own (END TURN where legal, a free
        kill in its place, else the policy's action; a step that passes a turn closes there), for at most
        `COMBAT_V_EXTRA_PLIES` plies; ``root_ids`` and ``root_det`` (required there) are each line's root slot and its
        world's determinization seed (the rerolls' replay and seeds: `_reroll_gen`)."""
        from sts_env.layout import END_TURN

        root_turn = ring["scalars"][slot][:, self.col_turn][par]
        # The boundary (module docs "The combat horizon of N turns"): a line closes at the first
        # decision whose turn exceeds ``stop_turn``, the root's plus N - 1 (N 1: the root's own).
        N = self.horizon_turns if turns is None else int(turns)
        P = self.max_plies if max_plies is None else int(max_plies)
        stop_turn = root_turn if N == 1 else root_turn + (N - 1)
        # Per line (numpy float32, the device code's operations in its order): the accumulated
        # return, the discount of the next value, whether it is open.
        ret = w1["r"].copy()
        disc = np.ones_like(ret) * self.gamma
        won = self._won_on(w1)  # a won combat whose next decision is another combat's (close_on_win)
        left = (self._left_combat(w1["turn"], root_turn) | won) & ~(w1["done"] | w1["err"])
        closed_win = won & ~(w1["done"] | w1["err"])
        open_ = ~(w1["done"] | w1["err"]) & (w1["turn"] <= stop_turn) & ~left
        # The leaf value of a line that closed at wave 1 (or any wave): r + gamma * (1 - term) * v,
        # from wave 1's values once they arrive.
        q_line = None
        closing = None  # the last ply's closed lines, valued once its wave's values arrive
        cur = w1
        idx = np.arange(len(par))  # line of each current leaf
        plies, forced, at_boundary, left_combat = 0, 0, int((~open_).sum()), int(left.sum())
        diag = None
        if self.line_diag:  # the diagnostic (`line_diag`): each line's close, outcome and ply
            diag = {"par": par.copy(), "act": act.copy(), "close": np.full(len(par), LINE_OPEN, dtype=np.int8),
                    "outcome": np.full(len(par), -1, dtype=np.int64), "ply": np.zeros(len(par), dtype=np.int32)}
            self._diag_close(diag, w1, np.flatnonzero(~open_), np.arange(len(par)), left, 0)
        took = np.zeros(len(par), dtype=bool)  # the lines that took a free kill (module docs)
        rec_cut = None if self.line_record is None else np.zeros(len(par), dtype=bool)  # (`line_record`: the lines the bound ended)
        # The win-probability mode (module docs "The win-probability mode of the combat search"): the lines' record (how
        # each closed, its actions, the rows V reads), wave 1's closes; the plies past the bound (none without the mode).
        pv = None
        if self.combat_v_net is not None:
            pv = self._pw_begin(g, par, act, root_turn, root_ids, root_det, P + COMBAT_V_EXTRA_PLIES)
            self._pw_close(pv, g, w1, np.flatnonzero(~open_), np.arange(len(par)), 0)
        # Within-world combat transposition aliasing: two open lines from the SAME determinized root slot (`root_ids`)
        # that reach identical public observations (`hashes` across all 17 tables) AND identical hidden world digest
        # (`pool_world_sig[:, 0]`, covering all 13 RNG streams + draw pile order + pools) are aliased to the first line,
        # stopping the duplicate immediately and copying the representative's final win probability at line close.
        use_transp = (self.combat_transposition and pv is not None and root_ids is not None
                      and bool(self._all_hash_tables) and bool(getattr(self.env, "world_sig_fields", None)))
        alias_of = np.full(len(par), -1, dtype=np.int64) if use_transp else None
        transp_saved = 0

        def _alias_open(wave_d: dict, line_ids: np.ndarray) -> None:
            nonlocal transp_saved
            open_rows = np.flatnonzero(open_[line_ids])
            if len(open_rows) < 2:
                return
            from .encoding.envsizes import row_keys

            blk_h = self._blocks[g].np["hashes"][open_rows]
            h_obs = row_keys(blk_h, self._all_hash_tables)
            wsig = self.env.pool_world_sig(wave_d["ids"][open_rows])[:, 0]
            rids = root_ids[line_ids[open_rows]]
            seen_t: dict[tuple[int, int, int], int] = {}
            for i in range(len(open_rows)):
                key = (int(rids[i]), int(h_obs[i]), int(wsig[i]))
                li = int(line_ids[open_rows[i]])
                rep = seen_t.get(key)
                if rep is None:
                    seen_t[key] = li
                else:
                    alias_of[li] = rep
                    open_[li] = False
                    transp_saved += 1

        if use_transp:
            _alias_open(w1, idx)
        # V at the turn starts only (module docs of that name): a line open at the bound plays on, each further ply as the
        # bound's own, as the win-probability mode's; False: the loop of before.
        vts = pv is None and getattr(self, "v_turn_start", False)
        for ply in range(P + COMBAT_V_EXTRA_PLIES if (pv is not None or vts) else P):
            sel = np.flatnonzero(open_[idx])
            if len(sel) == 0:
                break
            lines = idx[sel]
            if vts and ply >= P:  # the lines past their bound (counted: ``open_at_bound``, ``bound_plies``)
                bs = self._bound_stats
                if ply == P:
                    bs["open_at_bound"] = bs.get("open_at_bound", 0.0) + float(len(sel))
                bs["bound_plies"] = bs.get("bound_plies", 0.0) + float(len(sel))
            a = self._actions(cur)[sel]  # the argmax of the masked logits (the ply's one wait)
            if q_line is None:
                q_line = w1["q"].copy()
            self._close_lines(closing, q_line)
            legal_end = None
            if ply >= P - 1:  # the ply bound (and, under the mode, every ply past it): end the turn where it is still legal
                legal_end = cur["end_ok"][sel]
                a_own = a  # (the line's own action: `line_record`'s cut reads it; np.where makes a new array)
                a = np.where(legal_end, END_TURN, a)
            taken = None
            if self.take_kills:  # a node with a free kill plays one (module docs), the ply bound's END TURN too
                a, taken = self._take(cur, sel, a)
                took[lines[taken]] = True
            if legal_end is not None and ply == P - 1:  # the forced END TURNs a kill did not replace
                forced += int((legal_end & (a == END_TURN)).sum())
            if rec_cut is not None and legal_end is not None:  # (`line_record`: an END TURN the bound forced on the line)
                rec_cut[lines[legal_end & (a == END_TURN) & (a_own != END_TURN)]] = True
            if pv is not None:  # the line's action of this ply (the rerolls' replay); the plies past the bound, counted
                pv["acts"][lines, ply + 1] = a
                if ply >= P:
                    pv["open_at_bound"] += len(sel) if ply == P else 0
                    pv["extra_plies"] += len(sel)
                    pv["extra_forced"] += int((legal_end & (a == END_TURN)).sum())
            parent_v = cur["v"][sel]
            # The line's own slot stepped in place (nothing branches below the root action, so the
            # pool holds one state per line: module docs "Combat lines step in place").
            w = self._expand(cur["ids"][sel], a, cur["h0"][sel], cur["paid"][sel], parent_v, in_place=True, g=g,
                             wave=("combat", ply + 1), parent_turn=cur["turn"][sel], **self._exit_envs(par[lines], (cur, sel)),
                             **self._chg_kw(cur, sel), **self._tax_kw(cur, sel), **self._key_kw(cur, sel))
            if taken is not None and len(taken):
                self._take_stats["take/not_won"] = self._take_stats.get("take/not_won", 0.0) + float((~w["won"][taken]).sum())
            plies += len(sel)
            # Accumulate the reward; a line closes at a terminal, a cut, an error, the boundary's
            # turn or the combat's end (valued with this ply's values: `_close_lines`).
            ret[lines] += disc[lines] * w["r"]
            rt = root_turn[lines]
            st = rt if N == 1 else stop_turn[lines]
            won = self._won_on(w)
            left = (self._left_combat(w["turn"], rt) | won) & ~(w["done"] | w["err"])
            closed_win[lines] |= won & ~(w["done"] | w["err"])
            left_combat += int(left.sum())
            closed = w["done"] | w["err"] | (w["turn"] > st) | left
            if N > 1 and legal_end is not None:  # the ply bound's last ply: a line whose step passed a turn closes at that turn start
                closed = closed | (w["turn"] > cur["turn"][sel])
            c = np.flatnonzero(closed)
            closing = ("boundary", w, c, lines[c], ret[lines[c]], disc[lines[c]], parent_v[c])
            if diag is not None:
                self._diag_close(diag, w, c, lines, left, ply + 1)
            if pv is not None:  # the mode: how each closed line is valued, the rows V reads kept (the block is reused)
                self._pw_close(pv, g, w, c, lines, ply + 1)
            at_boundary += len(c)
            open_[lines[c]] = False
            if use_transp:
                _alias_open(w, lines)
            disc[lines] = disc[lines] * self.gamma
            cur = w
            idx = lines
            yield
        if q_line is None:  # no ply ran: wave 1's values (the line set's one wait)
            q_line = w1["q"].copy()
        self._close_lines(closing, q_line)
        # Lines still open after the bound (END_TURN was never legal, e.g. a select screen):
        # the critic at the last leaf.
        still = np.flatnonzero(open_[idx])
        if len(still):
            lines = idx[still]
            q_line[lines] = ret[lines] + disc[lines] * cur["v"][still]
            if rec_cut is not None:  # (`line_record`: still open after the bound)
                rec_cut[lines] = True
            if vts:  # (still open after the plies past the bound: V where they stand, no turn start; none is expected)
                self._bound_stats["open_past_bound"] = self._bound_stats.get("open_past_bound", 0.0) + float(len(still))
        if pv is not None:
            # The win-probability mode: the lines' values are their win probabilities (the returns and the critic's values
            # above are computed as before and not read); a line still open here, after the plies past the bound, has none.
            q_line = yield from self._pw_values(pv, g, idx[still], closed_win)
            if use_transp and transp_saved:
                aliased = np.flatnonzero(alias_of >= 0)
                reps = alias_of[aliased].copy()
                while True:
                    nxt = alias_of[reps]
                    m = nxt >= 0
                    if not m.any():
                        break
                    reps[m] = nxt[m]
                q_line[aliased] = q_line[reps]
                self._pw_stats["combat_v/transposed"] = self._pw_stats.get("combat_v/transposed", 0.0) + float(len(aliased))
        if rec_cut is not None:  # (`line_record`: the set's rewards along each line and the lines the bound ended)
            self.line_record[g] = (ret.copy(), rec_cut)
        if self._took is not None:
            self._took[par[took], act[took]] = True
        if self._closed_win is not None:
            self._closed_win[par[closed_win], act[closed_win]] = True
        if diag is not None:
            if pv is not None:  # (how each line was valued, `PW_HOW`'s codes; the rows V read and their lines; the rerolls' record)
                diag.update({k: pv[k] for k in ("how", "v_logit", "v_lines", "v_tables", "reroll", "win_rows") if k in pv})
            diag["q"] = q_line.copy()
            if self.last_line_close is None:  # (the diagnostic turned on after construction, outside `_improve_gen`'s reset)
                self.last_line_close = []
            self.last_line_close.append(diag)
        return plies, at_boundary, forced, left_combat, q_line

    @staticmethod
    def _diag_close(diag: dict, w: dict, c: np.ndarray, lines: np.ndarray, left: np.ndarray, ply: int) -> None:
        """`line_diag`'s record of the lines ``lines[c]`` a ply closed on wave ``w`` (its rows ``c``; ``left`` per row of the
        wave: left combat alive, or closed on a win): the close code (an error first, then a terminal end, an episode's
        truncation, a leaf out of combat, else the turn boundary), the outcome where the episode ended, the ply."""
        if len(c) == 0:
            return
        ls = lines[c]
        code = np.where(w["err"][c], LINE_ERROR, np.where(w["term"][c], LINE_TERMINAL, np.where(w["done"][c], LINE_TRUNCATED,
                        np.where(left[c], LINE_LEFT, LINE_BOUNDARY))))
        diag["close"][ls] = code
        diag["outcome"][ls] = np.where(w["done"][c], w["outcome"][c].astype(np.int64), -1)
        diag["ply"][ls] = ply

    def _close_lines(self, closing, q_line: np.ndarray) -> None:
        """The lines a ply closed, valued now that its wave's values are on the host (speed track
        C2): ``closing`` = (horizon, the wave, its closed rows, their lines, the lines' return and
        discount as the ply left them, the parents' values (the turn horizon) or the value at the
        parent (the combat-start horizon)), the device code's operations in its order."""
        if closing is None:
            return
        horizon, w, c, lines, ret, disc, parent = closing
        if len(c) == 0:
            return
        wv = w["v"][c]
        term = w["term"][c]
        if horizon == "boundary":
            leaf = np.where(w["err"][c], parent, wv)  # an errored step says nothing: the parent's value
            q_line[lines] = ret + disc * np.where(term, np.zeros_like(leaf), leaf)
        else:  # the combat-start horizon: an errored step takes the value at the parent
            value = ret + disc * np.where(term, np.zeros_like(wv), wv)
            q_line[lines] = np.where(w["err"][c], parent, value)

    def _won_on(self, w: dict) -> np.ndarray:
        """The children of a wave whose step won their combat and whose next decision is in another
        combat (``close_on_win``; A20's first Act-3 boss straight into the second's turn 1): no
        turn-0 decision lies between, so `_left_combat` misses them. Never in combat episodes, where
        a win ends the episode. All false without ``close_on_win``."""
        if not self.close_on_win:
            return np.zeros(len(w["won"]), dtype=bool)
        return w["won"] & (w["turn"] != 0)

    # -- the win-probability mode of the combat search (module docs of that name) --------------------------------------------
    def _pw_begin(self, g: int, par: np.ndarray, act: np.ndarray, root_turn: np.ndarray, root_ids, root_det, plies: int) -> dict:
        """The mode's record of a combat line set of ``len(par)`` lines (`_to_boundary_gen`): per line ``how`` it is valued
        (`PW_HOW`'s codes: `PW_NONE` until it closes), the close ``reason`` and the episode end (``end_out``, ``end_heart``)
        that `_p_lines` reads (a turn-boundary close stands as ``one_room``, V's logit its W logit; an end as ``other`` with
        its outcome; an engine error as ``error``; a line that never closes as ``ceiling``, a search bound; a line its
        rerolls value as ``fight_end``, which `_p_lines` leaves out), the index of its row among the set's rows kept for V
        (``v_at``, -1: none), the ply of the action that won its fight (``win_ply``, 0: the root's own) and its actions
        (``acts``: the root's, then one per ply, up to ``plies``), its root slot and its world's seed; the counters of the
        plies past the bound."""
        if root_ids is None or root_det is None:
            raise RuntimeError("combat_v_net: a line that wins its fight is replayed from its root slot and rerolled with seeds "
                               "from its world's: pass root_ids and root_det")
        L = len(par)
        self._cv_store.pop(g, None)  # (a call that raised mid-way leaves its rows: dropped)
        acts = np.full((L, plies + 1), -1, dtype=np.int32)
        acts[:, 0] = act
        return {"how": np.full(L, PW_NONE, dtype=np.int8), "reason": np.full(L, CEILING, dtype=np.int64),
                "end_out": np.full(L, -1, dtype=np.int64), "end_heart": np.zeros(L, dtype=bool), "v_at": np.full(L, -1, dtype=np.int64),
                "win_ply": np.full(L, -1, dtype=np.int64), "acts": acts, "par": par, "root_turn": root_turn,
                "root_ids": np.asarray(root_ids, dtype=np.uint32), "root_det": np.asarray(root_det, dtype=np.uint64),
                "open_at_bound": 0, "extra_plies": 0, "extra_forced": 0}

    def _pw_close(self, pv: dict, g: int, w: dict, c: np.ndarray, lines: np.ndarray, ply: int) -> None:
        """The mode's turn on the rows ``c`` of wave ``w`` that closed their lines ``lines[c]`` at ply ``ply`` (0: wave 1),
        into the set's record ``pv`` (`_pw_begin`): an engine error has no value; an episode's end takes the end rule (its
        outcome and whether the Heart was killed); a row out of combat with its episode going on (``scalars.turn`` 0: the
        line won its fight, or left it) is valued by the rerolls, ``ply`` the ply of the action that won; every other close
        is a turn boundary (the first decision past the stop turn, the bound's turn pass, a fight won straight into
        another's first turn) and takes V: the row's tables (the V network's own) are copied out of the wave's block now,
        while it holds them (the next wave on line set ``g`` overwrites it)."""
        if len(c) == 0:
            return
        ls = lines[c]
        err, done = w["err"][c], w["done"][c]
        out = (w["turn"][c] == 0) & (pv["root_turn"][ls] > 0) & ~done & ~err
        end = done & ~err
        v = ~done & ~err & ~out
        pv["how"][ls] = np.where(err, PW_NONE, np.where(done, PW_END, np.where(out, PW_REROLL, PW_V)))
        pv["reason"][ls] = np.where(err, ERROR, np.where(done, OTHER, np.where(out, FIGHT_END, ONE_ROOM)))
        pv["end_out"][ls[end]] = w["outcome"][c[end]]
        pv["end_heart"][ls[end]] = w["heart"][c[end]]
        pv["win_ply"][ls[out]] = ply
        if self.line_diag and out.any():  # (the diagnostic's copy of the winning rows: every table of the block)
            tabs = self._blocks[g].np
            pv.setdefault("win_rows", []).append((ls[out], {name: a[c[out]] for name, a in tabs.items()}))
        rows = c[v]
        if len(rows):
            blk = self._blocks[g]
            pv["v_at"][ls[v]] = self._w_store_add(blk.np, blk.k, rows, g, combat_v=True) + np.arange(len(rows))

    def _pw_values(self, pv: dict, g: int, still: np.ndarray, closed_win: np.ndarray):
        """The mode's values of a combat line set whose lines have closed (`_to_boundary_gen`'s end; ``still``: the lines
        still open after the plies past the bound; ``closed_win``: per line, closed where its fight was won into another):
        float32 ``[L]``, each line's **win probability**, NaN where it has none. The lines that won their fight inside the
        horizon: their rerolls' mean (`_reroll_gen`, the generator's yields). The turn-boundary closes: ``sigmoid`` of the V
        network's logit at the closing row, one pass of the line set over its kept rows (identical rows once:
        `_w_net_call`), float32. The ends: 1 where the Heart was killed, else 0 (`_p_lines`' end rule: a death, the env's
        caps, a stall, a forfeit, a keyless Act 3 victory). No value: an engine error, an UNIMPLEMENTED cut, a line still
        open. Adds the set's counts to the call's (``_pw_stats``: the ``combat_v/*`` diagnostics of the module docs)."""
        how, reason = pv["how"], pv["reason"]
        L = len(how)
        st = self._pw_stats
        add = lambda k, x: st.__setitem__(k, st.get(k, 0.0) + float(x))  # noqa: E731
        re = np.flatnonzero(how == PW_REROLL)
        p_re = None
        if len(re):
            p_re = yield from self._reroll_gen(pv, g, re)
        v_lines = np.flatnonzero(pv["v_at"] >= 0)
        if self.line_diag and len(v_lines):  # (the diagnostic's copy of the rows V reads, in its lines' order)
            parts = self._cv_store[g]["tables"]
            at = pv["v_at"][v_lines]
            pv["v_tables"] = {name: (parts[0][name] if len(parts) == 1 else np.concatenate([q[name] for q in parts]))[at] for name in self._cv_names}
        t0 = time.perf_counter()
        z = self._w_net_call(g, combat_v=True)
        add("combat_v/s", time.perf_counter() - t0)
        wz = np.full(L, np.nan, dtype=np.float32)
        wz[v_lines] = z[pv["v_at"][v_lines]]
        p, ps = self._p_lines(reason, wz, (pv["end_out"], pv["end_heart"]))
        if p_re is not None:
            p[re] = p_re
        valued = ~np.isnan(p)
        pv["v_logit"], pv["v_lines"] = wz, v_lines
        for key, x in (("lines", L), ("rows", len(v_lines)), ("closed_on_win", (closed_win & (how == PW_V)).sum()),
                       ("won", ps["macro/p_won"]), ("lost", ps["macro/p_lost"]), ("rerolled", len(re)),
                       ("out/error", ps["macro/p_out/error"]), ("out/unimplemented", ps["macro/p_out/unimplemented"]),
                       ("out/act_end", ps["macro/p_out/act_end"]), ("out/open", len(still)),
                       ("out/reroll", 0 if p_re is None else np.isnan(p_re).sum()), ("unvalued", (~valued).sum()),
                       ("p_sum", p[valued].sum(dtype=np.float64)), ("p_lines", valued.sum()),
                       ("open_at_bound", pv["open_at_bound"]), ("extra_plies", pv["extra_plies"]), ("extra_forced", pv["extra_forced"])):
            add(f"combat_v/{key}", x)
        return p

    def _reroll_gen(self, pv: dict, g: int, re: np.ndarray):
        """The rerolls of the lines ``re`` of a combat line set (those that won their fight inside the horizon: a row out
        of combat with the episode going on; module docs "The win-probability mode of the combat search"): float32
        ``[len(re)]``, each line's value, the mean of its copies' win probabilities (NaN where no copy has one). **The state
        before the winning action** (the rewards are drawn inside the winning step, so the redraw comes before it): the root
        slot itself where the root action wins; else the line's actions before the winning one replayed on a new copy of its
        root (``pool_expand(root, a0)``, then ``pool_step`` ply by ply: the line's own slot was stepped in place past the
        win, its root lives until the call's end, and a step is a function of the slot and the action; no network pass).
        **The copies:** ``combat_rerolls`` N of that state, each determinized again with its seed (``VecEnv.pool_fork``;
        `reroll_seeds`: a hash of the line's root world's seed and the copy's index alone, so every option of a root's world
        redraws alike and no stream is drawn); at N 0 one plain clone, the line's own world. **The walk:** the winning action
        re-applied in every copy and the copy played by the policy's argmax to the next map selection screen, by the
        helper `Lookahead`'s one room close (``_reroll``: `_expand` as a macro wave stepped in place, every copy armed;
        `_to_combat_start_gen`; `_p_lines`): ``sigmoid`` of ``combat_w_net`` there (one pass of the line set's copies, identical
        rows once), the end rule where the run ends first, no value at the walker's ceiling, an engine error and an
        UNIMPLEMENTED cut; a copy whose redraw changes what the winning action does plays on like any other. On the helper's
        own output block ``g``. A generator (the walk's waves yield as the lines' do). Adds the ``reroll/*`` counts to the
        call's (``_pw_stats``); under `line_diag` leaves the copies' record in ``pv["reroll"]``."""
        t0 = time.perf_counter()
        la, N = self._reroll, self.combat_rerolls
        C = max(N, 1)
        st = self._pw_stats
        add = lambda k, x: st.__setitem__(k, st.get(k, 0.0) + float(x))  # noqa: E731
        n = len(re)
        acts, ply = pv["acts"][re], pv["win_ply"][re]
        pre = pv["root_ids"][re].copy()
        ok = np.ones(n, dtype=bool)
        deep = np.flatnonzero(ply > 0)  # the lines whose win came after the root action: replayed
        replay = 0
        if len(deep):
            def ended(blk: dict, k: int) -> np.ndarray:
                return (blk["terminated"][:k] != 0) | (blk["truncated"][:k] != 0) | (blk["error_code"][:k] != 0)

            blk = la._wave(len(deep), g)
            ids = self.env.pool_expand(pre[deep], acts[deep, 0], blk)
            alive = ~ended(blk, len(deep))
            replay += len(deep)
            for i in range(1, int(ply.max())):
                sel = np.flatnonzero(alive & (ply[deep] > i))
                if len(sel) == 0:
                    break
                blk = la._wave(len(sel), g)
                self.env.pool_step(ids[sel], acts[deep[sel], i], blk)
                alive[sel] = ~ended(blk, len(sel))
                replay += len(sel)
            pre[deep] = ids
            ok[deep] = alive  # (a replay that ends or errors before the winning row is no replay of the line: none, by construction)
        L = np.flatnonzero(ok)
        line_of, copy = np.repeat(L, C), np.tile(np.arange(C), len(L))
        seeds = None if N == 0 else reroll_seeds(pv["root_det"][re[L]], N).reshape(-1)
        fids, failed = self.env.pool_fork(np.repeat(pre[L], C), seeds, strict=False)
        good = np.ones(len(fids), dtype=bool)
        good[failed] = False  # (a copy the determinizer refuses: none, a root it refuses is no root)
        fids, line_of, copy = fids[good], line_of[good], copy[good]
        m = len(fids)
        pc = np.full((n, C), np.nan, dtype=np.float64)
        rec = None
        if m:
            la._w_store.pop(g, None)  # (a call that raised mid-way leaves its rows: dropped)
            la._w_ran.pop(g, None)  # (this set's own count of the rows W runs: another set's walk may be in flight on the helper)
            envs = pv["par"][re[line_of]]
            armed = np.ones(m, dtype=bool)  # (the root of a copy's walk is a combat row: armed from its first step)
            w1 = la._expand(fids, acts[line_of, ply[line_of]], _take(self.h0, envs), _take(self.paid, envs), np.zeros(m, dtype=np.float32),
                            in_place=True, g=g, wave=("macro", 0), w_armed=armed)
            same = (w1["turn"] == 0) & ~w1["done"] & ~w1["err"]
            if self.line_diag:  # (the copies' rows after the winning step: at N 0 the lines' own, byte for byte)
                rec = {"first": {name: a[:m].copy() for name, a in la._blocks[g].np.items()}}
            yield
            _, length, reason = yield from la._to_combat_start_gen(w1, g, armed=armed)
            p_copy, ps = la._p_lines(reason, la._macro_line_wz, la._macro_line_end)
            pc[line_of, copy] = p_copy
            add("reroll/walk_plies", length.sum())
            st["reroll/walk_plies_max"] = max(st.get("reroll/walk_plies_max", 0.0), float(length.max()))
            add("reroll/same_end", same.sum())
            for code in np.unique(reason):
                add(f"reroll/closed/{CLOSE_REASONS[code]}", (reason == code).sum())
            for key, x in (("w_rows", ps["macro/p_rows"]), ("w_run", la._w_ran.pop(g, 0)), ("p_sum", ps["macro/p_sum"]), ("p_lines", ps["macro/p_lines"])):
                add(f"reroll/{key}", x)
            if rec is not None:
                rec.update(p=p_copy, reason=reason, plies=length, same=same, w_logit=la._macro_line_wz)
        valued = ~np.isnan(pc)
        k = valued.sum(1)
        tot = np.where(valued, pc, 0.0).sum(1)
        mean = tot / np.maximum(k, 1)
        p = np.where(k > 0, mean, np.nan).astype(np.float32)
        two = k >= 2  # the deviation of a line's copies' values (unbiased), over the lines with two
        sd = np.sqrt(np.where(valued, (pc - mean[:, None]) ** 2, 0.0).sum(1)[two] / (k[two] - 1))
        for key, x in (("lines", n), ("copies", m), ("replay_plies", replay), ("replay_bad", (~ok).sum()), ("fork_failed", len(failed)),
                       ("q_sd_sum", sd.sum()), ("q_sd_n", two.sum()), ("s", time.perf_counter() - t0)):
            add(f"reroll/{key}", x)
        if self.line_diag:
            pv["reroll"] = {"lines": re, "line_of": line_of, "copy": copy, "replay": ply, "p_copies": pc, "seeds": seeds, **(rec or {})}
        return p

    def _take(self, cur: dict, sel: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The free kills of a ply's line nodes (module docs): ``cur``'s rows ``sel`` with the
        policy's actions ``a``. The COMBAT_TURN nodes are probed on the pool
        (``VecEnv.pool_free_kill``: the prefilter, then the detector, the policy's play first);
        a node whose set is non-empty plays the policy's choice when it is in the set, else the
        set's play with the largest logit. Returns the actions and the positions in ``sel`` that
        take a kill; counts into ``_take_stats``."""
        from sts_env import layout

        st = self._take_stats
        cand = np.flatnonzero(cur["kind"][sel] == self.turn_code)
        if len(cand) == 0:
            return a, cand
        t0 = time.perf_counter()
        out = self.env.pool_free_kill(cur["ids"][sel[cand]], a[cand], self.take_audit)
        st["take/s"] = st.get("take/s", 0.0) + time.perf_counter() - t0
        flags, words = out[:, 3], out[:, :3]
        ran = (flags & layout.PROBE_RAN) != 0
        nonempty = (words != 0).any(1)
        has = ran & nonempty
        add = lambda k, v: st.__setitem__(k, st.get(k, 0.0) + float(v))  # noqa: E731
        add("take/probes", len(cand))
        add("take/ran", ran.sum())
        add("take/kills", has.sum())
        add("take/first_free", ((flags & layout.PROBE_FIRST_FREE) != 0).sum())
        if self.take_audit:
            add("take/audit_nodes", len(cand))
            add("take/audit_kills", nonempty.sum())
            add("take/audit_blind", (nonempty & ~ran).sum())
            add("take/audit_mismatch", ((flags & layout.PROBE_MISMATCH) != 0).sum())
        if not has.any():
            return a, cand[:0]
        rows = cand[has]
        km = layout.free_kill_mask(words[has])  # [H, 256]
        pol_in = km[np.arange(len(rows)), a[rows]]
        a = a.copy()
        if not pol_in.all():
            r = rows[~pol_in]
            km_t = self._to_dev(km[~pol_in])
            lg = cur["logits"][self._to_dev(sel[r].astype(np.int64))]
            # One host wait per ply with a replaced play (rare: about 0.5% of the probed nodes);
            # left as it is (the review's note), since the line's next expansion needs the action.
            a[r] = torch.where(km_t, lg, torch.full_like(lg, -1e9)).argmax(-1).cpu().numpy()
        add("take/replaced", (~pol_in).sum())
        return a, rows

    def _macro(self, ring, slot, ml, v_root, envs: np.ndarray, seeds: np.ndarray, stats: dict):
        """`_macro_gen` run to its end."""
        return _run(self._macro_gen(ring, slot, ml, v_root, envs, seeds, stats))

    def _macro_setup(self, ring, slot, envs: np.ndarray, seeds: np.ndarray, stats: dict, all_worlds: bool = False,
                     options: np.ndarray | None = None) -> dict:
        """`_macro_gen`'s first half (module docs): the out-of-combat roots ``envs`` determinized (K pool roots per env, its
        kind's K under ``macro_k_kinds``), the envs any of whose roots the determinizer refused flagged in ``last_unsearched``,
        the options (every legal one, whatever the kind: module docs; under ``options``, bool ``[N, 256]``, the option mask
        of module docs "The staged macro search", a root's legal options the mask holds and no other: the worlds, their
        seeds and each option's lines are those of the unmasked call) and the first line set's
        table (option-major, worlds ascending: line ``p * K + w`` at one K). Returns a dict: ``envs`` (the roots searched,
        ascending; empty when none could be determinized), ``kinds``, ``k_root`` (each root's first set's worlds), ``w_det``
        (the worlds determinized per root: ``k_root``, or M where larger under ``all_worlds``), ``roots``
        (``[R, W]`` pool slots by root and world; under K by kind or the expansion 0 past a root's own), ``envs_t``,
        ``legal_np`` (the roots' legal actions, whatever the mask: the map selection screen's test reads them, `_line_armed`),
        ``legal`` (the options expanded, on the device: every legal one; under ``options`` those of the mask, and what
        `_macro_finish` calls legal is then that set), ``j``, ``a``, ``j_t``, ``a_t``, ``n_opt``, ``k_opt``, ``lo``, ``lk``, ``le`` (line ``l``:
        option ``lo[l]`` on world ``lk[l]`` of env ``le[l]``), ``rollout``, ``ids`` (every slot determinized, the refused roots'
        included), ``bad_ids`` (the refused envs' slots) and ``expand_ok``. ``all_worlds`` (the asynchronous engine, under
        ``macro_k_max`` M; module docs "The asynchronous macro search"): every root's M worlds are determinized now, since the
        env moves on before the expansion's rule can fire, worlds K to M - 1 idle until it does; ``expand_ok`` is False at a
        root one of whose extra worlds was refused (a root determinized once is determinized again; a guard, as `_macro_gen`
        keeps one for its late determinization). False: the determinization of before, K worlds per root."""
        K, M = self.macro_k, self.macro_k_max
        kinds = ring["scalars"][slot][envs, self.col_kind]
        # The worlds per root (module docs "K by kind ..."): its kind's K, else macro_k (every root, the search of before).
        k_env = np.full(len(envs), K, dtype=np.int64) if self._macro_k_of is None else self._macro_k_of[kinds]
        kmax = int(k_env.max())
        if all_worlds and M > 0:  # the engine: the expansion's worlds too (their seeds the rule of `macro_world_seeds`, as the late ones')
            w_env = np.maximum(k_env, M)
            wt = max(kmax, M)
            flat = macro_world_seeds(seeds[envs], wt)[np.arange(wt)[None, :] < w_env[:, None]]
        elif self._macro_k_of is None:
            w_env = k_env
            flat = seeds[envs].reshape(-1)
        else:  # each root's first K_e worlds of its row (world w >= macro_k derived from world 0: `macro_world_seeds`)
            w_env = k_env
            flat = macro_world_seeds(seeds[envs], kmax)[np.arange(kmax)[None, :] < k_env[:, None]]
        ids, failed_idx = self.env.pool_roots(np.repeat(envs, w_env), flat, strict=False)
        owner = np.repeat(np.arange(len(envs)), w_env)  # the root of each pool root
        first = np.repeat(np.cumsum(w_env) - w_env, w_env)  # each pool root's root's first slot
        bad = np.zeros(len(envs), dtype=bool)
        expand_ok = np.ones(len(envs), dtype=bool)
        if len(failed_idx):  # an env any of whose K roots was refused acts by the policy alone
            f = np.asarray(failed_idx, dtype=np.int64)
            in_first = (f - first[f]) < k_env[owner[f]]  # (always, but for the engine's extra worlds)
            bad[np.unique(owner[f[in_first]])] = True
            expand_ok[np.unique(owner[f[~in_first]])] = False
        stats["macro/undeterminized"] = float(bad.sum())
        self.last_unsearched[envs[bad]] = True
        if self._macro_k_of is None and M == 0:
            roots = ids.reshape(-1, K)[~bad]
        else:  # [roots, worlds] with the expansion's columns (a root's columns past its K are set when it is expanded)
            roots = np.zeros((len(envs), max(kmax, M)), dtype=ids.dtype)
            roots[owner, np.arange(len(ids)) - first] = ids
            roots = roots[~bad]
        out = {"ids": ids, "bad_ids": ids[bad[owner]], "expand_ok": expand_ok[~bad], "rollout": self.macro_leaf == "fight_end"}
        envs, kinds, k_root = envs[~bad], kinds[~bad], k_env[~bad]
        out.update(envs=envs, kinds=kinds, k_root=k_root, w_det=w_env[~bad], roots=roots)
        if len(envs) == 0:
            return out
        envs_t = self._to_dev(envs)
        legal_np = ring["mask"][slot][envs] != 0
        # The options expanded: every legal one of every root (module docs); under an option mask (module docs "The staged
        # macro search") those it holds, a subset of each root's legal options, the same worlds under them.
        expand_np = legal_np if options is None else legal_np & options[envs]
        legal = self._to_dev(expand_np)
        j, a, j_t, a_t = self._options(expand_np)
        n_opt = len(j)
        k_opt = k_root[j]  # the worlds of each option's first line set
        if self._macro_k_of is None:
            lo, lk = np.repeat(np.arange(n_opt), K), np.tile(np.arange(K), n_opt)  # line l: option lo[l] on root lk[l]
        else:  # an option's lines contiguous, worlds ascending (line p * K + w at one K)
            lo = np.repeat(np.arange(n_opt), k_opt)
            lk = np.arange(len(lo)) - np.repeat(np.cumsum(k_opt) - k_opt, k_opt)
        le = envs[j[lo]]
        out.update(envs_t=envs_t, legal_np=legal_np, legal=legal, j=j, a=a, j_t=j_t, a_t=a_t, n_opt=n_opt, k_opt=k_opt,
                   lo=lo, lk=lk, le=le)
        return out

    def _root_wave(self, ring, slot, su: dict, lo: np.ndarray, lk: np.ndarray, le: np.ndarray, g: int) -> _Wave:
        """The root wave of the lines ``(lo, lk, le)`` of a root set (`_macro_setup`'s ``su``: line ``l`` is option ``lo[l]``
        on world ``lk[l]`` of env ``le[l]``) on line set ``g``'s block: each line's root option applied on its
        determinized root slot (`_expand`, not in place), with the roots' reward state, their values as the errored
        children's fallback, the roots' reward keywords (`_tax_root`, `_key_root`) and, under ``macro_w_net``, each line's
        ``armed`` flag after the step (`_line_armed`; under ``macro_ahead`` its closing floor instead, `_ahead_floors`). **The
        one call every macro line set starts with** (the lockstep
        search's): the first line set's, the adaptive expansion's second set's, and under ``macro_one_world`` the early
        wave's, a join's and the second set's (`_ow_early`, `_ow_joiner`, `_ow_second_gen`), so a line's root step is the
        same whenever its world starts. Whole up to `MACRO_WHOLE_MAX` rows at the old leaf, in chunks above it and under
        ``fight_end``."""
        j, a = su["j"], su["a"]
        cfl = self._ahead_floors(ring, slot)
        w_kw = {} if self.macro_w_net is None else {"w_armed": self._line_armed(su, lo)} if cfl is None else {"w_floor": cfl[le]}
        return self._expand(su["roots"][j[lo], lk], a[lo], _take(self.h0, le), _take(self.paid, le), ("root", le),
                            split=su["rollout"] or len(lo) > MACRO_WHOLE_MAX, g=g, wave=("macro", 0),
                            **self._tax_root(ring, slot, le, macro=True), **self._key_root(ring, slot, le, macro=True), **w_kw)

    def _ahead_floors(self, ring, slot) -> np.ndarray | None:
        """The floors ahead close (module docs "The floors ahead close"): each env's closing floor ``[N]``, its root's own
        row's floor + M (a line closes at the first map selection screen at that floor or past it); None with the switch
        off."""
        if self.macro_ahead is None:
            return None
        return ring["scalars"][slot][:, self.col_floor].astype(np.int64) + self.macro_ahead

    def _macro_fire(self, su: dict, q_np: np.ndarray, lg_of) -> tuple[dict, np.ndarray]:
        """The adaptive expansion's verdicts on a root set's first line sets (module docs "K by kind and the adaptive expansion
        at macro roots"): the combat roots' rule (`combat_k_fire`, ``expand_rule`` and ``expand_se``) on each K's roots below M,
        every rule's verdict kept for the would-fire diagnostics. ``su`` is `_macro_setup`'s dict, ``q_np`` the first sets'
        line values ``[L1]`` and ``lg_of`` a callable giving the roots' masked logits on the host ``[R, 256]`` (the "score"
        pair's prior ``l / T``; called under ``macro_beta`` > 0 alone). Returns ``(would {rule: bool [R]}, expanded bool [R])``."""
        M = self.macro_k_max
        envs, j, a, k_root, k_opt = su["envs"], su["j"], su["a"], su["k_root"], su["k_opt"]
        start = np.cumsum(k_opt) - k_opt  # an option's first line
        # The improved score's prior per option, l / T (the score's below), for the "score" pair: q_bar + (l / T) / beta (the
        # target's T under --search-macro-act-temp too: the expansion resolves what trains; module docs).
        lg = None
        if self.macro_beta > 0:
            lg = lg_of()[j, a].astype(np.float64)
            if self.macro_prior_temp != 1.0:
                lg = lg / self.macro_prior_temp
        would = {r: np.zeros(len(envs), dtype=bool) for r in EXPAND_RULES}
        for kk in np.unique(k_root[k_root < M]):
            opts = np.flatnonzero(k_opt == kk)
            q_g = q_np[start[opts][:, None] + np.arange(kk)[None, :]].astype(np.float64)
            fire = combat_k_fire(q_g, j[opts], self.macro_k_c, logit=None if lg is None else lg[opts], beta=self.macro_beta,
                                 se=self.expand_se)
            for r, f in fire.items():
                would[r][np.unique(j[opts][f])] = True
        return would, would[self.expand_rule].copy()

    def _macro_second(self, su: dict, expanded: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The expansion's second line set (module docs): worlds K to M - 1 of the roots ``expanded`` on their options, an
        option's lines contiguous, worlds ascending: ``(lo2, lk2, le2)`` as `_macro_setup`'s ``lo``, ``lk``, ``le``."""
        M = self.macro_k_max
        j, k_opt, envs = su["j"], su["k_opt"], su["envs"]
        opts2 = np.flatnonzero(expanded[j])
        n2 = M - k_opt[opts2]
        lo2 = np.repeat(opts2, n2)
        lk2 = np.repeat(k_opt[opts2], n2) + np.arange(len(lo2)) - np.repeat(np.cumsum(n2) - n2, n2)
        return lo2, lk2, envs[j[lo2]]

    def _macro_gen(self, ring, slot, ml, v_root, envs: np.ndarray, seeds: np.ndarray, stats: dict, g: int = 0, clear: bool = True,
                   options: np.ndarray | None = None):
        """The combat-start search of the out-of-combat roots ``envs`` (module docs): K pool roots
        per env (its kind's K under ``macro_k_kinds``), every legal option
        applied on each, the lines followed to the next combat's first decision (under ``fight_end`` through the fight to
        the first decision out of combat after it); under ``macro_k_max`` M a root whose two contenders by the expansion's
        rule (``expand_rule``, ``expand_se``: `combat_k_fire`) lie within ``macro_k_c`` standard errors gets worlds K to M - 1
        in a second line set once the first has closed (module docs "K by kind and the adaptive expansion at macro roots",
        "The expansion's contenders and standard error"). ``seeds``: the call's draw ``[N, macro_k]``, a root's world
        seeds `macro_world_seeds` of its row. Writes the ``kind/*`` and ``macro/*``
        diagnostics into ``stats`` and ``last_macro``, flags the envs whose roots could not be
        determinized in ``last_unsearched``. Returns ``(envs searched [R] numpy, q_bar [R, 256]
        at the legal options, 0 elsewhere, legal [R, 256])`` (R the roots searched; M below is ``macro_k_max``) (torch), or None when no root could be
        determinized. ``options`` (None: every legal option, the search of before): the option mask (`_macro_setup`; module
        docs "The staged macro search"), under which the options expanded, the returned ``legal`` and ``last_macro``'s
        ``expand`` are each root's legal options the mask holds. A generator (`_interleave`), on line set ``g``; ``clear`` False leaves the
        pool to the caller. The pieces (`_macro_setup`, `_macro_fire`, `_macro_second`, `_macro_finish`) are the asynchronous
        engine's too (module docs "The asynchronous macro search"), which runs the lines between them in its own waves."""
        M = self.macro_k_max
        su = self._macro_setup(ring, slot, envs, seeds, stats, options=options)
        envs, k_root, roots = su["envs"], su["k_root"], su["roots"]
        if len(envs) == 0:
            if clear:
                self._pool_clear()
            return None
        j, a, lo, lk, le, rollout = su["j"], su["a"], su["lo"], su["lk"], su["le"], su["rollout"]
        # One world for world-independent lines (module docs of that name): the first line set is then world 0 of every
        # option, with every world of the options the rule is not offered (`_ow_first`); an offered option's worlds 1..K-1
        # start inside the walk once its world-0 line has read its world (`_ow_early` at the root's step, `_ow_joiner` at a
        # later ply), never if it has not, and the K-world line table is assembled before `_macro_finish`
        # (`_ow_second_gen`, whose second line set is the safety net alone). Off (and at K 1): nothing is read, the search
        # of before.
        ow = self._ow_first(su) if self.macro_one_world and self.macro_k > 1 else None
        if ow is not None:
            lo, lk, le = ow["lo"], ow["lk"], ow["le"]
        # The errored children's fallback: their roots' values (on the host with the first wave's; under ``macro_w_net`` an
        # errored line has no value instead, `_p_lines`). Whole
        # waves at the old leaf up to MACRO_WHOLE_MAX rows (the defaults' batches, as before); in chunks above
        # it and under fight_end (module docs: a wave of K 100 worlds).
        wnet = self.macro_w_net is not None  # the second W at the one room close (module docs): wave 1's closing rows too
        wc = self.macro_world_check  # the world check (module docs): each line's root slot's signature, after its determinization
        if wc:
            self._wc_store.pop(g, None)  # (a call that raised mid-way leaves its rows: dropped)
            self._wc_trail.pop(g, None)
            wc_slots = roots[j[lo], lk]
            wc_root = (self.env.pool_world_sig(wc_slots), self.env.pool_world_sig(wc_slots, detail=True))
        self._w_rows = 0  # (the rows this call passes through the W network: ``macro/p_net_rows``)
        self._w_distinct = 0  # (``macro_w_net_pass="call"``: the rows its one pass ran, ``macro/p_net_run``)
        self._w_store.pop(g, None)  # (a call that raised mid-way leaves its rows: dropped)
        w1 = self._root_wave(ring, slot, su, lo, lk, le, g)
        if ow is not None:
            # One world: the offered options whose world-0 child has read its world at the root's own step run their other
            # worlds from here (`_ow_early`: a second root wave, walked with the first); the other offered options' other
            # worlds stand in the walk as placeholders, to start when their world-0 line reads its world (`_ow_joiner`).
            w1 = self._ow_early(ring, slot, su, ow, w1, g)
            lo, lk, le = ow["lo"], ow["lk"], ow["le"]
        # The floors ahead close (module docs "The floors ahead close"): each env's closing floor, its root's own row's floor + M.
        cfl = self._ahead_floors(ring, slot)
        yield
        # The fork close (module docs "The fork close"): each line's root's act, from the roots' own rows (a new act's first MAP
        # node closes the line).
        ract = ring["scalars"][slot][:, self.col_act] if self.macro_fork else None
        # The one room close and the waypoint log (module docs): each line's flag after its root's step, whether it has left
        # its root's own map selection screen (`_line_armed`; not passed otherwise: the call of before).
        arms = self.macro_one_room or self.macro_wp_log
        q_np, length, reason = yield from self._to_combat_start_gen(w1, g, *(() if ract is None else (ract[le],)),
                                                                    **({"armed": self._line_armed(su, lo)} if arms else {}),
                                                                    **({} if ow is None else {"join": self._ow_joiner(ring, slot, su, ow)}),
                                                                    **({} if cfl is None else {"close_floor": cfl[le]}))
        # The lines whose root option's own step errored. Their value: the root's (`_expand`'s ``q`` at an errored child), a
        # part of their option's mean; under ``macro_w_net`` none (NaN: left out of their option's mean, `_p_lines`).
        err_line = w1["err"]
        if wc:  # the world check: each line's own slot stands at its close (stepped in place; the pool is cleared after)
            wc_info, wc_stats = self._wc_result(su, g, length, reason, wc_root[0], self.env.pool_world_sig(w1["ids"]), wc_root[1],
                                                self.env.pool_world_sig(w1["ids"], detail=True))
        fight_plies, fights, stood = _line_counts(self._macro_line_counts)
        dyn = self._close_rooms is not None  # the dynamic leaf (module docs): the lines closed at an ELITE or a BOSS fight's end
        at_eb = self._macro_line_eb if dyn else None
        # the waypoint close (module docs): per line its plies and waypoints (the fork close keeps the waypoints: the ceiling's fallback)
        wp = self._macro_line_wp if self._wp_on else None  # (the one room close keeps the record too: zeros)
        fk = self._macro_line_fork if self.macro_fork else None  # the fork close: per line whether a new act's map choice closed it
        wl, ends = self._macro_line_wplog, self._macro_line_end  # the waypoint log (module docs): the set's records and ends, or None
        wz = self._macro_line_wz  # the second W at the one room close: the lines' win logits at their closes (None: off)
        if ow is not None:
            # One world for world-independent lines: the second set, then the K-world table (the lines not run: copies of
            # their option's world-0 line). From here on ``lo``, ``lk``, ``le`` and the per-line records are the full table's.
            rec = {"q": q_np, "length": length, "reason": reason, "err": err_line, "fight_plies": fight_plies, "fights": fights,
                   "stood": stood, "wp": wp, "ends": ends, "wz": wz}
            rec = yield from self._ow_second_gen(ring, slot, su, ow, w1, rec, g)
            lo, lk, le = su["lo"], su["lk"], su["le"]
            q_np, length, reason, err_line = rec["q"], rec["length"], rec["reason"], rec["err"]
            fight_plies, fights, stood, wp, ends, wz = rec["fight_plies"], rec["fights"], rec["stood"], rec["wp"], rec["ends"], rec["wz"]
        # The adaptive expansion (module docs "K by kind and the adaptive expansion at macro roots"): the rule of the
        # combat roots (`combat_k_fire`, ``expand_rule`` and ``expand_se``) on each K's roots below M, then worlds K to M - 1
        # of the roots it selects as a second line set (the same options, the same rules), their seeds the first's rule's
        # (`macro_world_seeds`). Every rule's verdict on the same first sets is kept for the would-fire diagnostics.
        expanded = np.zeros(len(envs), dtype=bool)
        n1, lines2, plies2 = len(lo), 0, 0
        would = None
        if M > 0:
            would, expanded = self._macro_fire(su, q_np, lambda: self._root_logits(ml)[envs])
            if expanded.any():
                sel = np.flatnonzero(expanded)
                need = M - k_root[sel]
                fl = macro_world_seeds(seeds[envs[sel]], M)[np.arange(M)[None, :] >= k_root[sel][:, None]]
                ids2, failed2 = self.env.pool_roots(np.repeat(envs[sel], need), fl, strict=False)
                own2 = np.repeat(np.arange(len(sel)), need)
                roots[sel[own2], np.repeat(k_root[sel], need) + np.arange(len(ids2)) - np.repeat(np.cumsum(need) - need, need)] = ids2
                if len(failed2):  # a root determinized once is determinized again; a guard all the same
                    expanded[sel[np.unique(own2[np.asarray(failed2, dtype=np.int64)])]] = False
            if expanded.any():
                lo2, lk2, le2 = self._macro_second(su, expanded)
                w2 = self._root_wave(ring, slot, su, lo2, lk2, le2, g)
                yield
                q2, length2, reason2 = yield from self._to_combat_start_gen(w2, g, *(() if ract is None else (ract[le2],)),
                                                                            **({"armed": self._line_armed(su, lo2)} if arms else {}),
                                                                            **({} if cfl is None else {"close_floor": cfl[le2]}))
                fp2, f2, st2 = _line_counts(self._macro_line_counts)
                if dyn:
                    at_eb = np.concatenate([at_eb, self._macro_line_eb])
                if wp is not None:
                    wp = tuple(np.concatenate([x, y]) for x, y in zip(wp, self._macro_line_wp))
                if fk is not None:
                    fk = np.concatenate([fk, self._macro_line_fork])
                if wl is not None:  # (the second set's lines follow the first's in the line table)
                    wl2 = self._macro_line_wplog
                    wl2["line"] += n1
                    wl = {f: np.concatenate([wl[f], wl2[f]]) for f in wl}
                    ends = tuple(np.concatenate([x, y]) for x, y in zip(ends, self._macro_line_end))
                lines2, plies2 = len(lo2), int(length2.sum())
                lo, lk, le = np.concatenate([lo, lo2]), np.concatenate([lk, lk2]), np.concatenate([le, le2])
                err_line = np.concatenate([err_line, w2["err"]])
                q_np, length, reason = np.concatenate([q_np, q2]), np.concatenate([length, length2]), np.concatenate([reason, reason2])
                fight_plies, fights = np.concatenate([fight_plies, fp2]), np.concatenate([fights, f2])
                stood = np.concatenate([stood, st2])
        self._sync("macro_diag")
        if clear:
            self._pool_clear()
        out, info = self._macro_finish(su, lo, lk, le, q_np, length, reason, err_line, fight_plies, fights, stood, at_eb, expanded, would,
                                       n1, lines2, plies2, stats, wp=wp, fork=fk, wplog=wl, ends=ends, wz=wz)
        if wnet:  # (the rows passed through the W network: the one room closes, ``macro/p_rows``, and no other)
            stats["macro/p_net_rows"] = float(self._w_rows)
            if self.macro_w_net_pass == "call":  # (the rows the call's one pass ran: the distinct ones)
                stats["macro/p_net_run"] = float(self._w_distinct)
        if wc:  # the world check's record and counts (module docs)
            info["macro"]["world_check"] = wc_info
            stats.update(wc_stats)
        if ow is not None:  # one world: the work counters count what ran; its own counts and record (module docs)
            self._ow_stats(su, ow, length, fight_plies, stats, info["macro"])
        self.last_macro, self._macro_valued = info["macro"], info["valued"]
        return out

    def _ow_first(self, su: dict) -> dict:
        """``macro_one_world`` (module docs "One world for world-independent lines"): the first line set of a root set
        (`_macro_setup`'s ``su``, whose line table is the K-world one: option-major, worlds ascending, K lines an option).
        *Offered* to the rule: the options of roots whose decision kind is off `ONE_WORLD_ALL_KINDS` and none of whose K
        determinized root slots is stopped (`VecEnv.pool_stopped`, read of all K slots of those roots: a determinization
        can stop one world's game alone, which world 0's line cannot speak for). The first set: **world 0 of every option,
        and worlds 1..K-1 of the options not offered** (in the table's order, so each option's first line in it is its
        world 0). Returns ``offered`` (bool per option), ``first`` (bool per line of the K-world table: in the first set),
        the set's ``lo``, ``lk``, ``le``, ``start`` (each option's world-0 line in the set), ``sig_root`` (uint64 ``[the
        offered options, 2]``: the world signature of each one's determinized world-0 root slot, `VecEnv.pool_world_sig`,
        read here, after `pool_roots`: a root slot is never stepped) and ``stopped`` (the roots with a stopped world)."""
        K = self.macro_k
        j, lo, lk, roots, n_opt = su["j"], su["lo"], su["lk"], su["roots"], su["n_opt"]
        offered = ~np.isin(su["kinds"][j], self._ow_all)
        sig_root, n_stopped = np.zeros((0, 2), dtype=np.uint64), 0
        if offered.any():
            r = np.unique(j[offered])
            stopped = self.env.pool_stopped(roots[r].reshape(-1)).reshape(len(r), K).any(1)
            if stopped.any():  # every world of every option of such a root, as for a listed kind
                dead = np.zeros(len(su["envs"]), dtype=bool)
                dead[r[stopped]] = True
                offered &= ~dead[j]
                r, n_stopped = r[~stopped], int(stopped.sum())
            at = np.full(len(su["envs"]), -1, dtype=np.int64)
            at[r] = np.arange(len(r))
            sig_root = self.env.pool_world_sig(roots[r, 0])[at[j[offered]]]
        first = (lk == 0) | ~offered[lo]
        lo1 = lo[first]
        return {"offered": offered, "first": first, "lo": lo1, "lk": lk[first], "le": su["le"][first],
                "start": np.searchsorted(lo1, np.arange(n_opt)), "sig_root": sig_root, "stopped": n_stopped}

    def _ow_lines(self, su: dict, opts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``macro_one_world``: worlds 1..K-1 of the options ``opts`` as a line table (option-major, worlds ascending):
        ``(lo, lk, le)`` as `_macro_setup`'s."""
        K = self.macro_k
        lo = np.repeat(opts, K - 1)
        return lo, np.tile(np.arange(1, K), len(opts)), su["envs"][su["j"][lo]]

    def _ow_early(self, ring, slot, su: dict, ow: dict, w1: _Wave, g: int) -> _Wave:
        """``macro_one_world`` (module docs "One world for world-independent lines"): the walked line set, right after the
        first set's root wave ``w1`` (launched, not awaited: the pool has stepped its slots). **The early options:** an
        offered option whose world-0 child's world signature has already moved at the root's own step (or whose root step
        errored) can no longer be flagged (the marks never go down), so its worlds 1..K-1 start now: a second root wave on
        the block ``g_ow`` (the first wave's leaf pass may still be reading line set ``g``'s), its rows behind the first's
        (`_ow_merge`). **The placeholders:** worlds 1..K-1 of every other offered option are lines of the walk too, behind
        those, with blank root rows marked as errors: closed from wave 1, never stepped, each costing a few bytes; the
        walker starts an option's when its world-0 line reads its world (`_ow_joiner`), and those of a flagged option are
        never run (their records are copies, `_ow_second_gen`). All of it is scheduling: which worlds run is the rule's
        alone. Sets ``ow["early"]`` and ``ow["wait"]`` (bool per option: the offered ones not early, undecided yet),
        ``ow["late"]`` and ``ow["flagged"]`` (none yet), ``ow["n_first"]`` and ``ow["n_run"]`` (the first set's lines; with
        the early ones'), ``ow["hold"]`` (per option the walk's index of its first placeholder, -1 without one),
        ``ow["joins"]`` (0), and extends ``ow["lo"]``, ``["lk"]``, ``["le"]`` to the walk's lines (the first set's, the early
        options', the placeholders'); returns the walk's root wave."""
        K = self.macro_k
        offered, n_opt = ow["offered"], su["n_opt"]
        early = np.zeros(n_opt, dtype=bool)
        o = np.flatnonzero(offered)
        if len(o):
            l0 = ow["start"][o]
            early[o] = (self.env.pool_world_sig(w1["ids"][l0]) != ow["sig_root"]).any(1) | w1["err"][l0]
        wait = offered & ~early
        n_first = len(ow["lo"])
        ow.update(early=early, wait=wait.copy(), late=np.zeros(n_opt, dtype=bool), flagged=np.zeros(n_opt, dtype=bool), n_first=n_first,
                  joins=0)
        parts = [(ow["lo"], ow["lk"], ow["le"])]
        opts = np.flatnonzero(early)
        if len(opts):
            parts.append(self._ow_lines(su, opts))
            self._w_store.pop(self.g_ow, None)  # (a call that raised mid-way leaves its rows: dropped)
            w1 = self._ow_merge(w1, self._root_wave(ring, slot, su, *parts[-1], self.g_ow), g, self.g_ow)
        n_run = n_first + len(opts) * (K - 1)
        hold = np.full(n_opt, -1, dtype=np.int64)
        opts = np.flatnonzero(wait)
        if len(opts):
            parts.append(self._ow_lines(su, opts))
            hold[opts] = n_run + np.arange(len(opts)) * (K - 1)
            w1 = self._ow_merge(w1, self._ow_blank(w1, len(opts) * (K - 1)), g, self.g_ow)
        ow.update(n_run=n_run, hold=hold, lo=np.concatenate([x[0] for x in parts]), lk=np.concatenate([x[1] for x in parts]),
                  le=np.concatenate([x[2] for x in parts]))
        return w1

    def _ow_blank(self, like: _Wave, k: int) -> _Wave:
        """``macro_one_world``: ``k`` placeholder rows of a root wave shaped as ``like`` (`_ow_early`): every per-row field
        zeros of its type, ``err`` set (so wave 1 closes their lines as errors: no close rule's turn, no fight, no end,
        nothing through the W network), the values 0; no pass, no slot."""
        w = _Wave()
        for key, x in like.items():
            if key in ("v", "q", "_acts", "wz", "wz_kept", "_pending", "_vfb", "_wz_at"):
                continue
            w[key] = np.zeros((k,) + x.shape[1:], dtype=x.dtype) if isinstance(x, np.ndarray) else None
        w["err"][:] = True
        w.update(v=np.zeros(k, dtype=np.float32), q=np.zeros(k, dtype=np.float32), _acts=np.zeros(k, dtype=np.int32))
        w._resolver = None
        return w

    def _ow_merge(self, wa: _Wave, wb: _Wave, g: int, gb: int) -> _Wave:
        """``macro_one_world``: two waves of one line set as one wave (`_expand`'s `_Wave`; ``wa`` on line set ``g``'s
        block, ``wb`` a root wave on ``gb``'s, or blank rows), ``wa``'s rows first: every per-row numpy field
        concatenated, the values (``v``, ``q``, ``_acts``, the second W's ``wz``) once both waves' leaf passes are read
        (the merged wave's one wait: `_Wave`'s resolver), and under ``macro_w_net_pass="call"`` ``wb``'s stored closing
        rows moved behind ``wa``'s in line set ``g``'s store (``wz_kept``: the rows of the merged wave, the index of the
        first among the stored rows; ``wa``'s must be the last the set stored). **The tensors** (``logits``, ``mask``:
        a wave's own decisions on the device) are dropped, None: a macro line reads its wave's actions and values alone.
        A field of another type is refused rather than dropped (a new field of `_expand`'s must be given its rule here)."""
        na, nb = len(wa["ids"]), len(wb["ids"])
        own = ("_pending", "_vfb", "_wz_at", "wz_kept", "v", "q", "_acts", "wz")  # (each wave's own, or made on resolution)
        w = _Wave()
        for key in dict.fromkeys(list(wa) + list(wb)):
            if key in own:
                continue
            if key not in wa or key not in wb:
                raise RuntimeError(f"macro_one_world: the waves' field {key!r} is in one of the two waves alone")
            x, y = wa[key], wb[key]
            if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
                w[key] = np.concatenate([x, y])
            elif all(v is None or isinstance(v, torch.Tensor) for v in (x, y)):
                w[key] = None
            else:
                raise RuntimeError(f"macro_one_world: no rule to merge the waves' field {key!r} ({type(x).__name__}, {type(y).__name__})")
        if self.macro_w_net is not None and self.macro_w_net_pass == "call":
            ka, kb = wa.get("wz_kept"), wb.get("wz_kept")
            base_b = self._w_store.get(g, {"n": 0})["n"]  # (where wb's stored rows go: behind everything line set g stored)
            sb = self._w_store.pop(gb, None)
            if sb and sb["n"]:
                sa = self._w_store.setdefault(g, {"n": 0, "tables": []})
                sa["tables"].extend(sb["tables"])
                sa["n"] += sb["n"]
            if ka is not None or kb is not None:
                rows = [r for r in ((ka[0] if ka is not None else None), (kb[0] + na if kb is not None else None)) if r is not None]
                w["wz_kept"] = (np.concatenate(rows), ka[1] if ka is not None else base_b + kb[1])

        def resolve(m: _Wave) -> None:
            self._resolve(wa)
            self._resolve(wb)
            for key in ("v", "q", "_acts"):
                m[key] = np.concatenate([wa[key], wb[key]])
            if "wz" in wa or "wz" in wb:  # (the per-wave W pass: the logits at each wave's closing rows, NaN elsewhere)
                nan = np.float32("nan")
                m["wz"] = np.concatenate([wa["wz"] if "wz" in wa else np.full(na, nan, dtype=np.float32),
                                          wb["wz"] if "wz" in wb else np.full(nb, nan, dtype=np.float32)])

        w._resolver = resolve
        return w

    def _ow_joiner(self, ring, slot, su: dict, ow: dict):
        """``macro_one_world`` (module docs "One world for world-independent lines"): the walker's ``join`` for the line set
        `_ow_early` made (`_to_combat_start_gen`'s docs). After every ply, the world-0 lines of the options still waiting
        (offered, not early, undecided) that were stepped in it are read (`VecEnv.pool_world_sig` of their slots: the pool
        has stepped them, whatever the leaf pass's state): one whose signature has **moved** from its determinized root's
        (or whose step errored) has read its world, so its option is *late* and its worlds 1..K-1 start at once: a root
        wave for its placeholder lines on the block ``g_ow``, returned to the walker, which walks them on with the rest
        (they ride the first walk's waves: no walk of their own); one that **closed unmoved** makes its option *flagged*;
        the others wait on. Scheduling alone, as `_ow_early`."""
        K = self.macro_k
        lo, lk = ow["lo"], ow["lk"]  # (the walk's lines: each one's option and world)
        wait, late, flagged, hold = ow["wait"], ow["late"], ow["flagged"], ow["hold"]
        sig = np.zeros((su["n_opt"], 2), dtype=np.uint64)
        sig[ow["offered"]] = ow["sig_root"]
        ow["sig"] = sig
        steps = np.arange(K - 1)

        def join(w, lines, rs):
            if not wait.any():
                return None
            o = lo[lines]
            rows = np.flatnonzero(wait[o] & (lk[lines] == 0))
            if len(rows) == 0:
                return None
            o = o[rows]
            moved = (self.env.pool_world_sig(w["ids"][rows]) != sig[o]).any(1) | w["err"][rows] | (rs[rows] == ERROR)
            gone, kept = o[moved], o[~moved & (rs[rows] != OPEN)]
            wait[gone] = wait[kept] = False
            late[gone] = True
            flagged[kept] = True
            if len(gone) == 0:
                return None
            J = (hold[gone][:, None] + steps[None, :]).reshape(-1)
            ow["joins"] += 1
            return self._root_wave(ring, slot, su, lo[J], lk[J], ow["le"][J], self.g_ow), J

        return join

    def _ow_second_gen(self, ring, slot, su: dict, ow: dict, w1: dict, rec: dict, g: int):
        """``macro_one_world`` (module docs "One world for world-independent lines"): once the walk (`_ow_early`'s line set
        under `_ow_joiner`; ``w1`` its root wave, ``rec`` its per-line records in the walk's order: ``q``, ``length``,
        ``reason``, ``err``, ``fight_plies``, ``fights``, ``stood`` and, where the search keeps them, ``wp`` (the waypoint
        record's tuple), ``ends`` (the lines' episode ends) and ``wz`` (the second W's logits)) has closed:

        1. *The options still waiting:* those whose world-0 line closed at the root wave (never stepped by a ply) or was
           stopped by the ceiling. Each is **flagged** when its world-0 line's slot, standing at its close (stepped in
           place; the pool is cleared after), has the world signature of its determinized root slot, both words
           (`VecEnv.pool_world_sig`), its root step did not error and it did not close on an engine error (a stopped
           game's step is marked in the signature; a panic's broken slot may move nothing: a belt beside it).
        2. *The second line set:* worlds 1..K-1 of the waiting options that are not flagged, in a walk of their own, as
           the expansion's second set: the schedule's safety net (none while the joins run: an option whose world-0 line
           read its world joined at that ply; a join that was skipped, or an early read that missed, leaves some).
        3. *The K-world table:* every per-line record gathered into `_macro_setup`'s table (option-major, worlds
           ascending, K lines an option): a line that ran is its own, a flagged option's worlds 1..K-1 are **copies of its
           world-0 line** (value, plies, close, error flag, fight counts, ``stood``, the waypoint record, the episode end,
           the W logit).

        Sets ``ow["ran"]`` (bool per line of the K-world table) and ``ow["second"]`` (the second set's lines); returns the
        records of the K-world table. A generator, as `_macro_gen`."""
        K = self.macro_k
        n_opt = su["n_opt"]
        lo, lk = su["lo"], su["lk"]
        start, offered, first, early, n_first = ow["start"], ow["offered"], ow["first"], ow["early"], ow["n_first"]
        wait, late, flagged, hold = ow["wait"], ow["late"], ow["flagged"], ow["hold"]
        o = np.flatnonzero(wait)
        if len(o):
            l0 = start[o]
            sig = ow.get("sig")
            root = sig[o] if sig is not None else ow["sig_root"][(np.cumsum(offered) - 1)[o]]
            unchanged = (self.env.pool_world_sig(w1["ids"][l0]) == root).all(1)
            ok = unchanged & ~np.asarray(rec["err"], dtype=bool)[l0] & (rec["reason"][l0] != ERROR)
            flagged[o[ok]] = True
            late[o[~ok]] = True
            wait[o] = False
            o = o[~ok]
        if len(o):
            lo2, lk2, le2 = self._ow_lines(su, o)
            w2 = self._root_wave(ring, slot, su, lo2, lk2, le2, g)
            yield
            q2, length2, reason2 = yield from self._to_combat_start_gen(w2, g, armed=self._line_armed(su, lo2))
            fp2, f2, st2 = _line_counts(self._macro_line_counts)
            rec2 = {"q": q2, "length": length2, "reason": reason2, "err": w2["err"], "fight_plies": fp2, "fights": f2, "stood": st2,
                    "wp": self._macro_line_wp if self._wp_on else None, "ends": self._macro_line_end, "wz": self._macro_line_wz}
            J = (hold[o][:, None] + np.arange(K - 1)[None, :]).reshape(-1)  # (their placeholder lines: the records go there)
            for name, x in rec.items():
                if x is None:
                    continue
                for u, v in zip(x, rec2[name]) if isinstance(x, tuple) else ((x, rec2[name]),):
                    u[J] = v
        # The K-world table: each line's source among the walk's lines; a flagged option's other worlds: its world-0 line.
        src = np.empty(len(lo), dtype=np.int64)
        src[first] = np.arange(n_first)
        rest = ~first  # (lines of offered options, worlds 1..K-1)
        copy = rest & flagged[lo]
        src[copy] = start[lo[copy]]
        base = hold.copy()  # (an option's other worlds in the walk: its placeholder lines, or among the early ones)
        base[early] = n_first + np.arange(int(early.sum())) * (K - 1)
        own = rest & ~flagged[lo]
        src[own] = base[lo[own]] + (lk[own] - 1)
        ow.update(ran=~copy, second=len(o) * (K - 1))

        def table(x):
            if x is None:
                return None
            if isinstance(x, tuple):
                return tuple(np.asarray(u)[src] for u in x)
            return np.asarray(x)[src]

        return {name: table(x) for name, x in rec.items()}

    def _ow_stats(self, su: dict, ow: dict, length: np.ndarray, fight_plies: np.ndarray, stats: dict, macro: dict) -> None:
        """``macro_one_world`` (module docs "One world for world-independent lines"): after `_macro_finish` on the K-world
        table, the diagnostics that mean **work done** count the lines that ran (``macro/lines``, ``macro/plies``,
        ``macro/combat_plies`` and their ``kind/<K>/`` splits: a copied line is no work), the setting's own counts
        (``macro/ow_*``) and ``macro["one_world"]``, the per-option record."""
        j, lo, kinds, ran = su["j"], su["lo"], su["kinds"], ow["ran"]
        line_kind = kinds[j[lo]]
        stats["macro/lines"] = float(ran.sum())
        stats["macro/plies"] = float(length[ran].sum())
        if su["rollout"]:
            stats["macro/combat_plies"] = float(fight_plies[ran].sum())
        for code in np.unique(kinds):
            name, on = self.kind_names[code], (line_kind == code) & ran
            stats[f"kind/{name}/lines"] = float(on.sum())
            stats[f"kind/{name}/plies"] = float(length[on].sum())
            if su["rollout"]:
                stats[f"kind/{name}/combat_plies"] = float(fight_plies[on].sum())
        stats["macro/ow_options"] = float(ow["offered"].sum())
        stats["macro/ow_flagged"] = float(ow["flagged"].sum())
        stats["macro/ow_lines_saved"] = float((~ran).sum())
        stats["macro/ow_rows_saved"] = float(length[~ran].sum())
        stats["macro/ow_early_lines"] = float(ow["early"].sum() * (self.macro_k - 1))
        stats["macro/ow_late_lines"] = float(ow["late"].sum() * (self.macro_k - 1))
        stats["macro/ow_join_waves"] = float(ow["joins"])
        stats["macro/ow_second_lines"] = float(ow["second"])
        stats["macro/ow_stopped_roots"] = float(ow["stopped"])
        macro["one_world"] = {"env": su["envs"][j], "action": su["a"], "kind": kinds[j], "offered": ow["offered"],
                              "early": ow["early"], "late": ow["late"], "flagged": ow["flagged"], "ran": ran}

    def _macro_finish(self, su: dict, lo, lk, le, q_np, length, reason, err_line, fight_plies, fights, stood, at_eb, expanded, would,
                      n1: int, lines2: int, plies2: int, stats: dict, wp: tuple | None = None, fork: np.ndarray | None = None,
                      wplog: dict | None = None, ends: tuple | None = None, wz: np.ndarray | None = None):
        """`_macro_gen`'s second half (module docs): from a root set's lines (``lo``, ``lk``, ``le`` the line table, the
        expansion's second set after the first's; per line its value ``q_np``, plies ``length``, close ``reason``, whether its
        root step errored ``err_line``, its plies in fights, the fights it played into, whether it stood in one at its close
        and, under the dynamic leaf, ``at_eb``) and the roots' expansion (``expanded``, ``would``, the first set's lines ``n1``,
        the second set's ``lines2`` and rows ``plies2``), the per-option mean ``q_bar`` over its worlds (on the device, as
        before), the roots' ``q_m`` (``q_bar`` at every legal option, every one of which has lines; 0 where illegal), the
        options with a searched q (``valued``: those with a line whose root step did not error), the per-line table
        `last_macro` holds and the ``kind/*`` and ``macro/*`` diagnostics into ``stats`` (under the waypoint close ``wp``,
        per line its plies from its fight's end to its close and the waypoints it
        passed: ``waypoint_plies``, ``waypoints`` in the line table, ``macro/waypoint_plies_sum``, ``macro/waypoint_plies_max``
        and ``macro/ceiling_waypoint`` in ``stats``, module docs "The waypoint close"; under the fork close ``fork``, per line
        whether a new act's first map choice closed it: ``fork_act`` in the line table, ``macro/fork_act``,
        ``macro/fork_plies_sum`` and ``macro/fork_fights_sum`` (the ``fork`` closes' plies and fights) in ``stats``, module docs
        "The fork close"; under the waypoint log ``wplog``, the lines' records, `WP_LOG_FIELDS`' columns ordered by line then
        node: ``wp_log`` beside the line table, and ``ends``, per line the outcome code its close ended on and whether the Heart
        was killed there: ``outcome`` and ``heart_killed`` in the line table, module docs "The waypoint log"; under ``macro_w_net``
        ``wz``, per line the W network's win logit at its one room close, NaN elsewhere, with ``ends``: the lines' values are
        then their **win probabilities** (`_p_lines`; ``q_np`` is not read), an option's ``q_bar`` the mean over its worlds
        with one, an option with none the mean of its root's other options' (0 without one) and not ``valued``; ``p`` and
        ``w_logit`` in the line table, the ``macro/p_*`` diagnostics, module docs "The second W at the one room close"). Under
        an option mask (`_macro_setup`'s ``options``; module docs "The staged macro search") "legal" reads **the options
        expanded** throughout: ``su["legal"]`` is that set, so ``q_m``, ``valued``, ``last_macro``'s ``expand`` and the
        returned mask hold a root's masked options alone (the mean of a root's other options that an option without a value
        takes, the ``kind/*`` option counts and the world diagnostics are over them too). Returns ``((envs, q_m, legal), {"valued":
        ..., "macro": ...})``: `_macro_gen`'s return value and what it assigns to ``_macro_valued`` and ``last_macro``."""
        M, dev = self.macro_k_max, self.device
        envs, kinds, k_root, legal = su["envs"], su["kinds"], su["k_root"], su["legal"]
        j, a, j_t, a_t, k_opt, n_opt, rollout = su["j"], su["a"], su["j_t"], su["a_t"], su["k_opt"], su["n_opt"], su["rollout"]
        dyn = at_eb is not None
        fights = np.asarray(fights).astype(np.int64)  # per line the fights it played into
        entered = fights > 0  # whether it played into one (at N 1 the line's in_fight of before)
        w_root = np.where(expanded, M, k_root)  # each root's worlds in all
        w_opt = w_root[j]
        pw = wz is not None  # the second W at the one room close (module docs): the lines' values are win probabilities
        if pw:
            q_np, p_stats = self._p_lines(reason, wz, ends)
        # One K for every option and no second line set: the line table is the one of before (option-major, K lines an option).
        whole = not expanded.any() and bool((k_opt == k_opt[0]).all())
        W = int(k_opt[0]) if whole else int(w_root.max())
        lo_t, lk_t = self._h2d(torch.long, lo, lk)
        (q_line,) = self._h2d(torch.float32, q_np)  # the lines' values, on the device in one copy
        q_k = torch.full((len(envs), W, legal.shape[1]), float("nan"), device=dev)
        q_k[j_t[lo_t], lk_t, a_t[lo_t]] = q_line
        groups = []  # per world count w: (w, the line values [P, w] of the options with w worlds, on the device)
        if whole:
            q_bar = q_line.view(n_opt, W).nanmean(1) if pw else q_line.view(n_opt, W).mean(1)
        else:  # the mean over each option's own worlds, one reduction per world count (a root's lines in world order)
            line_of = np.full((n_opt, W), -1, dtype=np.int64)
            line_of[lo, lk] = np.arange(len(lo))
            q_bar = torch.empty(n_opt, dtype=torch.float32, device=dev)
            for w in np.unique(w_opt):
                o = np.flatnonzero(w_opt == w)
                o_t, idx_t = self._to_dev(o), self._to_dev(line_of[o, :w])
                vals = q_line[idx_t]
                q_bar[o_t] = vals.nanmean(1) if pw else vals.mean(1)
                groups.append((int(w), vals))
        unvalued = None
        if pw:
            # The second W at the one room close: an option none of whose worlds has a value takes the mean of its root's
            # other options' q_bar (no information: its score against them is its prior's), 0 at a root without one.
            none = q_bar.isnan()
            unvalued = none.cpu().numpy()
            if unvalued.any():
                ok = ~none
                tot = torch.zeros(len(envs), dtype=torch.float32, device=dev).index_add_(0, j_t[ok], q_bar[ok])
                cnt = torch.zeros(len(envs), dtype=torch.float32, device=dev).index_add_(0, j_t[ok], torch.ones_like(q_bar[ok]))
                q_bar = torch.where(none, (tot / cnt.clamp_min(1.0))[j_t], q_bar)
        # q_bar at every legal option (each has its lines; an option whose every root step errored holds the root's own
        # value, its lines' fallback), 0 where illegal.
        q_m = torch.zeros(legal.shape, dtype=torch.float32, device=dev)
        q_m[j_t, a_t] = q_bar
        # The options with a searched q (the improved root value's, `_root_value`): not every one of their lines errored at
        # the root option (an option's lines: `lo`).
        err_opt = np.bincount(lo, weights=err_line, minlength=n_opt) == np.bincount(lo, minlength=n_opt)
        if pw:  # (the options without a value on any world: every line errored, or was left out)
            err_opt = unvalued
        valued = legal
        if err_opt.any():
            je, ae = self._h2d(torch.long, j[err_opt], a[err_opt])
            valued = legal.index_put((je, ae), torch.zeros((), dtype=torch.bool, device=dev))
        macro = {  # ``expand``: the options with lines, every legal one (what `rollout_trace.compact_macro` reads)
            "envs": envs, "expand": legal.cpu(), "q_k": q_k.cpu(),
            "lines": {"env": le, "root": lk, "action": a[lo], "plies": length, "reason": reason, "combat_plies": fight_plies,
                      "entered_fight": entered, "fights": fights, "in_fight": stood,
                      # (a line whose root step errored: its q_k is the root's value; NaN under ``macro_w_net``)
                      "err": np.asarray(err_line, dtype=bool)},
        }
        if dyn:  # the dynamic leaf (module docs): per line whether it closed at the end of an ELITE or a BOSS fight
            macro["lines"]["at_elite_boss"] = at_eb
        if wp is not None:  # the waypoint close (module docs): per line its plies past its fight's end and the waypoints it passed
            macro["lines"]["waypoint_plies"] = np.asarray(wp[0], dtype=np.int64)
            macro["lines"]["waypoints"] = np.asarray(wp[1], dtype=np.int64)
        if fork is not None:  # the fork close (module docs): per line whether a new act's first map choice closed it
            macro["lines"]["fork_act"] = np.asarray(fork, dtype=bool)
        if wplog is not None:  # the waypoint log (module docs): a record per MAP decision a line stood at; the lines' ends
            macro["wp_log"] = wplog
        if wplog is not None or pw:
            macro["lines"]["outcome"] = np.asarray(ends[0], dtype=np.int64)
            macro["lines"]["heart_killed"] = np.asarray(ends[1], dtype=bool)
        if pw:  # the second W at the one room close: per line its win probability (NaN: left out) and the W network's logit
            macro["lines"]["p"] = q_np
            macro["lines"]["w_logit"] = np.asarray(wz, dtype=np.float32)
            p_stats["macro/p_unvalued"] = float(unvalued.sum())
            stats.update(p_stats)
        if self._macro_k_of is not None or M > 0:  # K by kind, the expansion: each root's worlds and whether it was expanded
            macro.update(worlds=w_root, expanded=expanded)
        # Diagnostics (module docs).
        n_exp = np.bincount(j, minlength=len(envs))  # the options expanded per root: every legal one
        line_kind = kinds[j[lo]]
        stats["macro/roots"] = float(len(envs))
        stats["macro/lines"] = float(len(lo))
        stats["macro/plies"] = float(length.sum())
        stats["macro/line_len_max"] = float(length.max())
        for code, name in enumerate(CLOSE_REASONS):
            stats[f"macro/closed/{name}"] = float((reason == code).sum())
        if rollout:  # the fights the lines played out (module docs "The rollout leaf, ...")
            stats["macro/combat_plies"] = float(fight_plies.sum())
            stats["macro/fights_entered"] = float(entered.sum())
            stats["macro/fight_deaths"] = float((entered & (reason == DEATH)).sum())
            if self.macro_fights > 1:  # the N-fight leaf (module docs): the fights played, the deaths of lines standing in a fight
                stats["macro/fights_played"] = float(fights.sum())
                stats["macro/deaths_in_fight"] = float((stood & (reason == DEATH)).sum())
            if dyn:  # the dynamic leaf (module docs): the fight_end lines closed at an ELITE or a BOSS fight's end
                stats["macro/closed_at_elite_boss"] = float(at_eb.sum())
            if wp is not None:  # the waypoint close (module docs): the plies from the fight's end to the MAP node, the ceiling's fallbacks
                at_wp = reason == WAYPOINT
                stats["macro/waypoint_plies_sum"] = float(wp[0][at_wp].sum())
                stats["macro/waypoint_plies_max"] = float(wp[0][at_wp].max()) if at_wp.any() else 0.0
                stats["macro/ceiling_waypoint"] = float(((reason == CEILING) & (wp[1] > 0)).sum())
                # the split (module docs): the cuts whose last waypoint was a y' (the close of before's fallback stands at it; under
                # macro_waypoint_map it falls back to the MAP node before, where there is one), and those standing at a MAP node
                stats["macro/ceiling_waypoint_yprime"] = float(((reason == CEILING) & wp[2]).sum())
                stats["macro/ceiling_waypoint_map"] = float(((reason == CEILING) & (wp[1] > 0) & ~wp[2]).sum())
            if fork is not None:  # the fork close (module docs): the fork closes' plies and fights, those by a new act's map choice
                at_f = reason == FORK
                stats["macro/fork_plies_sum"] = float(length[at_f].sum())
                stats["macro/fork_fights_sum"] = float(fights[at_f].sum())
                stats["macro/fork_act"] = float(np.asarray(fork, dtype=bool).sum())
        if M > 0:  # the adaptive expansion (module docs "K by kind ..."): its roots, lines and rows, and the rows it saved
            stats["macro/expanded_roots"] = float(expanded.sum())
            for r in EXPAND_RULES:  # the roots each rule would have expanded (below M; the chosen SE), from the same first sets
                if self.macro_beta > 0 or r == "q":
                    stats[f"macro/expand_would_fire/{r}"] = float(would[r].sum())
            stats["macro/expanded_lines"] = float(lines2)
            stats["macro/expanded_plies"] = float(plies2)
            # Against every root at M: a root below M left unexpanded would have taken (M - K) / K times its first set's rows more.
            rows = np.bincount(j[lo[:n1]], weights=length[:n1], minlength=len(envs))
            keep = (k_root < M) & ~expanded
            stats["macro/rows_saved"] = float((rows[keep] * (M - k_root[keep]) / k_root[keep]).sum())
        for code in np.unique(kinds):
            name, at, on = self.kind_names[code], kinds == code, line_kind == code
            stats[f"kind/{name}/options"] = float(n_exp[at].sum())
            stats[f"kind/{name}/lines"] = float(on.sum())
            stats[f"kind/{name}/plies"] = float(length[on].sum())
            stats[f"kind/{name}/line_len_max"] = float(length[on].max())
            if rollout:
                stats[f"kind/{name}/combat_plies"] = float(fight_plies[on].sum())
            if M > 0:
                stats[f"kind/{name}/expanded_roots"] = float(expanded[at].sum())
        if whole and W >= 2:  # what K buys: do the worlds disagree on the best option, and by how much
            multi = n_exp >= 2
            best = torch.nan_to_num(q_k, nan=float("-inf")).argmax(-1)  # [R, K]
            differs = (best != best[:, :1]).any(1).cpu().numpy()
            stats["macro/world_roots"] = float(multi.sum())
            stats["macro/world_differs"] = float((differs & multi).sum())
            stats["macro/q_sd_sum"] = float((_nan_sd(q_line.view(n_opt, W)) if pw else q_line.view(n_opt, W).std(1)).sum())
            stats["macro/q_sd_n"] = float(n_opt)
        elif not whole and (w_root >= 2).any():  # the same over each root's own worlds (at least two)
            multi = (n_exp >= 2) & (w_root >= 2)
            best = torch.nan_to_num(q_k, nan=float("-inf")).argmax(-1)  # [R, W]
            own = torch.arange(W, device=dev)[None, :] < self._to_dev(w_root)[:, None]
            differs = ((best != best[:, :1]) & own).any(1).cpu().numpy()
            stats["macro/world_roots"] = float(multi.sum())
            stats["macro/world_differs"] = float((differs & multi).sum())
            stats["macro/q_sd_sum"] = float(sum(float((_nan_sd(vals) if pw else vals.std(1)).sum()) for w, vals in groups if w >= 2))
            stats["macro/q_sd_n"] = float(sum(len(vals) for w, vals in groups if w >= 2))
        return (envs, q_m, legal), {"valued": valued, "macro": macro}

    def _p_lines(self, reason: np.ndarray, wz: np.ndarray, ends: tuple) -> tuple[np.ndarray, dict[str, float]]:
        """The macro lines' values as win probabilities under ``macro_w_net`` (module docs "The second W at the one room
        close"), from their close reasons, the W network's logits at their one room closes (``wz``, NaN elsewhere) and their
        episode ends (``ends``: the outcome code a close ended on, -1 where the episode went on or the step errored, and
        whether the Heart was killed there). **A ``one_room`` close:** ``sigmoid(logit)`` (float64, rounded to float32).
        **A close that ended the run:** 1 where the Heart was killed, else 0: a death, the run's end without the Heart (a
        keyless Act 3 VICTORY), the env's turn and decision caps, a stall, a forfeit: every end the evaluation counts as
        no win. **Left out** (NaN: the world is no part of its option's mean): an end that is not the run's (an act
        episode's ACT_END without the Heart, an UNIMPLEMENTED cut), an engine error, the ceiling's cut, and any other
        close (none exists under the one room close). Returns ``(p [L] float32, the diagnostics)``: ``macro/p_rows`` (the
        lines valued by the network), ``macro/p_won`` and ``macro/p_lost`` (the ends valued 1 and 0), ``macro/p_out`` (the
        lines left out) and ``macro/p_out/<why>`` (``ceiling``, ``error``, ``unimplemented``, ``act_end``, ``other``),
        ``macro/p_sum`` and ``macro/p_lines`` (the valued lines' sum and count: `RATIOS`' ``macro/p_mean``)."""
        out_code, heart = np.asarray(ends[0], dtype=np.int64), np.asarray(ends[1], dtype=bool)
        code = self.outcome.get
        p = np.full(len(reason), np.nan, dtype=np.float32)
        one = (reason == ONE_ROOM) | (reason == AHEAD)  # (the close at a map selection screen, by either rule)
        if np.isnan(wz[one]).any() or not np.isnan(wz[~one]).all():
            raise RuntimeError("macro_w_net: the rows the W network evaluated are not the one room closes (a close without a "
                               f"logit: {int(np.isnan(wz[one]).sum())}; a logit without a close: {int((~np.isnan(wz[~one])).sum())})")
        p[one] = (1.0 / (1.0 + np.exp(-wz[one].astype(np.float64)))).astype(np.float32)
        ended = ~one & (out_code >= 0)
        unimpl = ended & (out_code == code("UNIMPLEMENTED", -1))
        act = ended & (out_code == code("ACT_END", -1)) & ~heart  # an act episode's end: the run goes on
        over = ended & ~unimpl & ~act
        p[over] = heart[over].astype(np.float32)
        out = ~one & ~over
        valued = ~out
        why = {"ceiling": out & (reason == CEILING), "error": out & (reason == ERROR), "unimplemented": unimpl, "act_end": act}
        why["other"] = out & ~np.logical_or.reduce(list(why.values()))
        stats = {"macro/p_rows": float(one.sum()), "macro/p_won": float((over & heart).sum()), "macro/p_lost": float((over & ~heart).sum()),
                 "macro/p_out": float(out.sum()), "macro/p_sum": float(p[valued].sum(dtype=np.float64)), "macro/p_lines": float(valued.sum())}
        stats.update({f"macro/p_out/{k}": float(v.sum()) for k, v in why.items()})
        return p, stats

    def _close_reasons(self, w: dict, in_fight: np.ndarray | None = None, at_n: np.ndarray | None = None) -> np.ndarray:
        """Why each child of a wave closes its macro line (`CLOSE_REASONS` codes), or `OPEN`: an
        engine error; an end by its outcome (ACT_END, death, UNIMPLEMENTED, the env's turn or
        decision cap, other); a decision of a combat kind in combat (the next fight's start:
        ``scalars.turn`` at least 1, so a select kind the env showed out of combat would not end a
        line early). Under ``macro_leaf="fight_end"`` (module docs) ``in_fight`` (bool per row; None:
        none) says which rows' lines were playing a fight out before this step: a fight's decision
        closes no line, except (``elite_boss``) a line not in a fight at the first decision of a fight
        outside an ELITE or a BOSS room (``combat_start``, as before), and a line that was in a fight
        closes at the first decision out of combat that is not of a combat kind (``fight_end``). ``at_n`` (bool per row;
        None: every row, the leaf of one fight) says which rows' fight is their line's N-th (``macro_fights``, module docs
        "The N-fight rollout leaf"): the fight's end closes those alone, the others stay `OPEN` (the caller marks them out
        of their fight). Under ``to_elite_boss`` (module docs "The dynamic leaf") the end of a fight in an ELITE or a BOSS
        room (the wave's ``room`` at that decision: the fight's own) closes the line too, whatever its count: ``at_n`` is
        ``at_n | room in (ELITE, BOSS)`` when both ``in_fight`` and ``at_n`` are given (at N 1 ``at_n`` is None and every
        fight's end closes its line anyway)."""
        code = self.outcome.get
        if self._close_rooms is not None and in_fight is not None and at_n is not None:
            at_n = np.asarray(at_n, dtype=bool) | np.isin(w["room"], self._close_rooms)
        out = np.full(len(w["done"]), OPEN, dtype=np.int64)
        fight = np.isin(w["kind"], self.combat_codes) & (w["turn"] > 0)
        if self.macro_leaf != "fight_end":
            out[fight] = COMBAT_START
        else:
            was = np.zeros(len(out), dtype=bool) if in_fight is None else in_fight
            if self._rollout_rooms is not None:  # elite_boss: a fight in another room closes the line at its start
                out[fight & ~was & ~np.isin(w["room"], self._rollout_rooms)] = COMBAT_START
            end = was & (w["turn"] == 0) & ~np.isin(w["kind"], self.combat_codes)
            out[end if at_n is None else end & at_n] = FIGHT_END
        oc = w["outcome"].astype(np.int64)
        done = w["done"]
        out[done] = OTHER
        out[done & np.isin(oc, [code("ACT_END", -1), code("VICTORY", -1)])] = ACT_END
        out[done & (oc == code("DEATH", -1))] = DEATH
        if self.key_forfeit:  # the env's key forfeit (schema 1.25): its FORFEIT ends close as OTHER (a terminal: the rewards
            # alone, the refund and the penalty in them), counted apart (``macro/closed_forfeit``)
            self._forfeit_closed += int((done & ~w["err"] & (oc == code("FORFEIT", -1))).sum())
        out[done & np.isin(oc, self.cap_codes)] = ENV_CAP
        out[done & (oc == code("UNIMPLEMENTED", -1))] = UNIMPLEMENTED
        out[w["err"]] = ERROR
        return out

    def _wp_rows(self, w: dict, was: np.ndarray) -> np.ndarray:
        """The rows of a macro wave standing at a waypoint the ceiling's fallback may take (module docs "The waypoint close"): a
        MAP decision, or (unless ``macro_waypoint_map``) the first COMBAT_REWARD decision after a fight (y'; ``was``: which
        rows' lines were in a fight before the step). The caller keeps the open rows alone. Under the one room close none
        (module docs "The one room close": a line closes at its first map selection screen, and nothing it passes before, a
        done room's Proceed row or a fight's y', is a fallback: a ceiling cut is its rewards alone)."""
        ooc = w["turn"] == 0
        if self._screen_close:  # (the floors ahead close likewise: module docs "The floors ahead close")
            return np.zeros(len(ooc), dtype=bool)
        if self.macro_waypoint_map:
            return ooc & (w["kind"] == self._map_code)
        return ooc & ((w["kind"] == self._map_code) | (was & (w["kind"] == self._reward_code)))

    def _wp_yp(self, w: dict, was: np.ndarray) -> np.ndarray:
        """The rows of a macro wave standing at a fight's y' (the first COMBAT_REWARD decision after it; ``was`` as `_wp_rows`
        takes it): whatever the fallback's rule, the record of whether a line passed one after its last MAP node
        (``macro/ceiling_waypoint_yprime``: the ceiling's cuts the close of before values at a y')."""
        return (w["turn"] == 0) & was & (w["kind"] == self._reward_code)

    def _wp_close(self, rs: np.ndarray, w: dict, to_map: np.ndarray, to_why: np.ndarray, in_fight: np.ndarray) -> None:
        """The waypoint close's turn on a ply's rows (module docs "The waypoint close"), in place: a row closing as
        ``fight_end`` (its line's fight-end close condition) stays open instead, its line out of its fight and running to
        the next MAP node (``to_map``; ``to_why`` the close reason it will take there, ``waypoint``, unless the cap sent it
        first), and an open row of a running line that stands at a MAP decision closes with its line's reason. The arrays
        are aligned with the wave's rows (the lockstep walker passes its lines' slices and writes them back)."""
        fe = rs == FIGHT_END
        if fe.any():
            in_fight[fe] = False  # the fight is over: the line goes on out of combat
            new = fe & ~to_map
            to_map[new] = True
            to_why[new] = WAYPOINT
            rs[fe] = OPEN
        close = (rs == OPEN) & to_map & (w["turn"] == 0) & (w["kind"] == self._map_code)
        rs[close] = to_why[close]

    def _fork_close(self, rs: np.ndarray, w: dict, fights: np.ndarray, root_act: np.ndarray, in_fight: np.ndarray,
                    armed: np.ndarray | None = None, close_floor: np.ndarray | None = None) -> np.ndarray:
        """The fork close's turn on a ply's rows (module docs "The fork close"), in place: a row closing as ``fight_end`` (its
        line's N-th or later fight over) stays open instead, its line out of its fight; an open row standing at a MAP decision
        closes as ``fork`` when its line has fought at least ``macro_fights`` fights and the node is a fork (``choices`` >= 2:
        the legal actions beyond the potion verbs, the wave's own mask), or when the row's act is past its line's root's
        (``root_act``: a new act's first map choice, whatever the count). Returns which rows closed by the act rule (bool,
        aligned with the rows). The arrays are aligned with the wave's rows (the lockstep walker passes its lines' slices and
        writes ``in_fight`` back). **The one room close's turn too** (``macro_one_room``; module docs "The one room close"): the
        fight-end rows stay open the same way (every fight's end, whatever ``macro_fights``: a line out of combat at a row
        that is not of a combat kind is out of its fight), and an open row standing at a **map selection screen** (the
        wave's ``select``: a MAP decision out of combat with a legal map choice; never a done room's Proceed row) closes as
        ``one_room`` when its line is ``armed`` (bool per row: the line has left its root's own map selection screen, or
        its root was none), whatever its fights, its choices and its act (``fights`` and ``root_act`` are not read: None
        serves; no row closes by the act rule). **The floors ahead close's turn too** (``macro_ahead`` M; module docs "The
        floors ahead close"): the same, the condition a floor: an open row standing at a map selection screen whose floor
        (the wave's ``floor_at``) is at least its line's ``close_floor`` (per row: the root's floor + M) closes as ``ahead``;
        ``armed`` is not read."""
        fe = rs == FIGHT_END
        if fe.any():
            in_fight[fe] = False  # the fight is over: the line goes on out of combat
            rs[fe] = OPEN
        if self._screen_close:  # the first map selection screen an armed line stands at closes it
            ahead = self.macro_ahead is not None
            if (close_floor if ahead else armed) is None:
                raise RuntimeError("macro_one_room closes the lines that have left their root's map selection screen: pass armed "
                                   "(macro_ahead those at their closing floor: pass close_floor)")
            over = (rs == OPEN) & in_fight & (w["turn"] == 0) & ~np.isin(w["kind"], self.combat_codes)
            in_fight[over] = False  # (a fight before the N-th too: ``macro_fights`` is not read under the switch)
            if ahead:  # the floors ahead close: the first map selection screen whose floor is at least the root's + M
                rs[(rs == OPEN) & w["select"] & (w["floor_at"] >= close_floor)] = AHEAD
            else:
                rs[(rs == OPEN) & w["select"] & armed] = ONE_ROOM
            return np.zeros(len(rs), dtype=bool)
        at_map = (rs == OPEN) & (w["turn"] == 0) & (w["kind"] == self._map_code)
        new_act = at_map & (w["act"] > root_act)
        close = new_act | (at_map & (fights >= self.macro_fights) & (w["choices"] >= 2))
        rs[close] = FORK
        return new_act

    def _to_combat_start(self, w1: dict, root_act: np.ndarray | None = None, armed: np.ndarray | None = None,
                         close_floor: np.ndarray | None = None):
        """`_to_combat_start_gen` run to its end."""
        return _run(self._to_combat_start_gen(w1, root_act=root_act, armed=armed, close_floor=close_floor))

    def _line_armed(self, su: dict, lo: np.ndarray) -> np.ndarray:
        """Per line of a root set (`_macro_setup`'s ``su``; ``lo`` the lines' options) whether its root's step took it off its
        root's own map selection screen (module docs "The one room close"): its root is no map selection screen (a MAP
        decision with a legal map choice, read from the root's own row and mask), or its option is a map choice (a
        CHOOSE_OPTION action there: the travel). A line that is not (a potion verb at a map selection screen) is armed by the
        first map choice it takes (`_arm`, whose turn this is at the root)."""
        root_sel = map_select(0, su["kinds"], su["legal_np"], self._map_code)  # (a macro root is out of combat: turn 0)
        return ~root_sel[su["j"][lo]] | _map_choice(su["a"][lo])

    @staticmethod
    def _arm(armed: np.ndarray, select: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """``armed`` after a ply (both walkers): for a line that stood at a map selection screen (``select``, its row before
        the ply), whether it took a map choice there (``actions``): the travel arms it for the next screen, a potion verb,
        which leaves it standing on the same screen, disarms it, so a screen counts (and closes) at the line's first
        standing alone; elsewhere the flag is carried. So a line is armed when it has taken a travel since it last stood at
        a map selection screen, or has stood at none and its root was none."""
        return np.where(select, _map_choice(actions), armed)

    def _to_combat_start_gen(self, w1: dict, g: int = 0, root_act: np.ndarray | None = None, armed: np.ndarray | None = None,
                             join=None, close_floor: np.ndarray | None = None):
        """Follows every macro line from its wave-1 child (module docs): the policy's argmax at
        each decision, the line's own slot stepped in place, until a decision of a combat kind
        (under ``macro_leaf="fight_end"`` the first decision out of combat after the fight it played
        out, a fight it does not play closing it at its start; under ``macro_fights`` N after its N-th
        fight, the decisions between its fights taken as the others out of combat; under ``to_elite_boss`` also after its
        first ELITE or BOSS fight, module docs "The dynamic leaf"), a terminal, a cut or an engine
        error, the ply cap (``macro_max_plies`` plies at decisions out of combat, the line standing
        out of combat) or the ceiling (``macro_ceiling`` plies in all, the root option included):
        at the cap and the ceiling the critic where the line stands (under ``w_at_x0`` False a line at
        the ceiling inside a fight: its rewards alone). Returns ``(q [L] numpy float32,
        plies [L] numpy (the root option included), close reason [L] numpy)`` and leaves each line's
        plies at decisions in a fight, the fights it played into (a fight's first decision reached
        with the line open: a turn-0 -> turn > 0 transition) and whether it stood in a fight where it
        closed in ``_macro_line_counts`` (zeros under ``combat_start``), and under ``to_elite_boss`` whether it closed at an
        ELITE or a BOSS fight's end in ``_macro_line_eb`` (None otherwise), and under ``macro_waypoint`` (module docs "The
        waypoint close": a line meeting its fight-end close condition runs on to the next MAP node and closes there,
        ``waypoint``; one at the cap out of combat likewise, ``cap``; one the ceiling cuts is valued at the last waypoint it
        passed, its rewards alone when it passed none) its plies from its fight's end to its close and the waypoints it
        passed in ``_macro_line_wp`` (None otherwise), and under ``macro_fork`` (module docs "The fork close": a line closes
        at a MAP fork after its N-th fight or at a new act's first map choice, ``fork``, never at a fight's end nor at the
        cap; the ceiling's cut valued at the last waypoint passed; ``root_act`` each line's root's act, required) whether it
        closed by the act rule in ``_macro_line_fork`` (None otherwise); under ``macro_one_room`` (module docs "The one room
        close": a line closes at the first map selection screen it stands at once it has left its root's own, wave 1's
        included, ``one_room``, never at a fight's end, at a done room's Proceed row nor at the cap; the ceiling's cut its
        rewards alone; ``armed`` each line's flag after its root's step, `_line_armed`, required) nothing more; under
        ``macro_ahead`` (module docs "The floors ahead close": the same close at the first map selection screen whose floor is at
        least the line's ``close_floor``, its root's floor + M, required; ``ahead``) nothing more either; under
        ``macro_wp_log`` with one of those rules (module docs "The waypoint log"; ``armed`` required too) a record per
        MAP decision a line stands at in ``_macro_line_wplog`` (`WP_LOG_FIELDS`, ``line`` the line set's index; None
        otherwise) and each line's episode end in ``_macro_line_end`` (the env's outcome code where its close ended its
        episode, -1 elsewhere, and whether the Heart was killed there). A generator, as `_to_boundary_gen` (the bookkeeping
        numpy, a closed line valued when its ply's values arrive), over waves while a line is open; under
        ``combat_start`` every ply counts toward the cap and the ceiling lies above it, so its waves,
        pool calls and values are those of the fixed ``macro_max_plies`` loop of before. ``join`` (None: the walk of
        before; ``macro_one_world``, module docs "One world for world-independent lines", `_ow_joiner`): called after every
        ply as ``join(w, lines, rs)`` (the ply's wave, its rows' lines and close reasons), it may return ``(wj, J)``: a root
        wave ``wj`` (launched) for lines ``J`` of this set that have stood closed since wave 1 as placeholders (never
        stepped: ``w1``'s rows for them are blanks marked as errors). Those lines **start now**: their state is made from
        ``wj`` as wave 1 makes a line's, ``w1["err"][J]`` takes ``wj``'s, and ``wj``'s rows join the ply's wave (`_ow_merge`),
        so they are walked on with the others."""
        if join is not None and self.macro_ahead is not None:  # (`Lookahead` refuses the pair: a guard for a caller of its own)
            raise RuntimeError("the walk's joins (macro_one_world) are built on the one room close's armed lines: not beside macro_ahead")
        n_lines = len(w1["ids"])
        fresh: list = []  # (``join``: the root waves joined since their values were last taken, each with its lines)
        ret = w1["r"].copy()
        disc = np.ones_like(ret) * self.gamma  # gamma^t of the next ply t
        q_line = None  # a line closed at wave 1: r + gamma * (1 - term) * v (the parent's on an error), once wave 1's values arrive
        closing = None
        length = np.ones(n_lines, dtype=np.int64)
        # The ply accounting (module docs): per line its plies at decisions out of combat after the root
        # option (the cap's count) and in a fight, (fight_end) whether it is playing a fight out and the
        # fights it played into. At N 1 a line in a fight closes at the fight's end, so ``in_fight`` is
        # also whether it played into one; under ``macro_fights`` N a line whose fight ended before its
        # N-th goes on out of combat (``in_fight`` False again) into the next (module docs "The N-fight
        # rollout leaf").
        rollout = self.macro_leaf == "fight_end"
        nf = self.macro_fights
        ooc_plies = np.zeros(n_lines, dtype=np.int64)
        fight_plies = np.zeros(n_lines, dtype=np.int64)
        in_fight = np.zeros(n_lines, dtype=bool)
        fights = np.zeros(n_lines, dtype=np.int64)
        # to_elite_boss (module docs "The dynamic leaf"): per line whether it closed at the end of a fight in an ELITE or a BOSS
        # room (``fight_end``; the N-th fight's included); None under the other rooms.
        at_eb = np.zeros(n_lines, dtype=bool) if self._close_rooms is not None else None
        reason = self._close_reasons(w1, in_fight if rollout else None)
        if rollout:
            enter = (reason == OPEN) & np.isin(w1["kind"], self.combat_codes) & (w1["turn"] > 0)
            in_fight |= enter
            fights += enter
        # The waypoint close (module docs "The waypoint close"): per line whether it runs to the next MAP node and the close it
        # takes there, the waypoints it passed (the return, discount and W at the last one: the ceiling's fallback) and its
        # plies past its fight's end; per row of the current wave whether it stands at a waypoint (recorded at the next ply,
        # when the wave's values are on the host). Wave 1's rows stand at none but a MAP node (no fight yet).
        fork = self.macro_fork
        # The two rules that close a line at a MAP decision alone (module docs "The fork close", "The one room close": no close
        # at a fight's end nor at the cap, `_fork_close`'s turn); they share the waypoint record (the ceiling's fallback).
        mapc = self._map_close
        wp_on = self._wp_on
        if wp_on:
            to_map = np.zeros(n_lines, dtype=bool)
            to_why = np.full(n_lines, OPEN, dtype=np.int64)
            wp_n = np.zeros(n_lines, dtype=np.int64)
            wp_ret, wp_disc, wp_v = (np.zeros(n_lines, dtype=np.float32) for _ in range(3))
            wp_plies = np.zeros(n_lines, dtype=np.int64)
            wp_yp = np.zeros(n_lines, dtype=bool)  # the line passed a fight's y' after its last MAP node (the stats' split)
            # The one room close and the waypoint log (module docs): per line whether it has left its root's own map selection
            # screen (the close's condition; the log's ``room`` count), from its root's step on (`_line_armed`).
            if self.macro_one_room or self.macro_wp_log:
                if armed is None:
                    raise RuntimeError("macro_one_room and macro_wp_log read each line's armed flag (`_line_armed`): pass armed")
                armed = np.asarray(armed, dtype=bool).copy()
            else:
                armed = None
            if mapc:
                # Wave 1's rows: under the fork close they close by the act rule alone (no fight yet), under the one room
                # close at a map selection screen (an armed line: a root option that leads straight to one); the others run on.
                if fork:
                    if root_act is None:
                        raise RuntimeError("macro_fork compares each line's act with its root's: pass root_act")
                    root_act = np.asarray(root_act)
                fork_act = np.zeros(n_lines, dtype=bool)
                if self.macro_ahead is not None:
                    if close_floor is None:
                        raise RuntimeError("macro_ahead closes each line at its closing floor (its root's floor + M): pass close_floor")
                    close_floor = np.asarray(close_floor, dtype=np.int64)
                fork_act |= self._fork_close(reason, w1, fights, root_act, in_fight, armed, close_floor)
            wp_mark = (reason == OPEN) & self._wp_rows(w1, np.zeros(n_lines, dtype=bool))
        else:
            armed = None
        # The world check (module docs "The world check"): the closing rows kept as the lines close, wave 1's here.
        wc = self.macro_world_check
        if wc:
            c0 = np.flatnonzero(reason != OPEN)
            self._wc_keep(g, c0, c0)
            self._wc_note(g, np.arange(n_lines), 0)  # (the trail: the rows after the root options' steps)
        # The waypoint log (module docs "The waypoint log"): a record per MAP decision a line stands at, the row's ordinal and
        # the map selection screen's counted per line; a wave's records take W once its values are on the host
        # (``log_wait``: the next ply); each line's episode end where its close is one.
        log = wp_on and self.macro_wp_log
        if log:
            log_n, log_rooms = np.zeros(n_lines, dtype=np.int64), np.zeros(n_lines, dtype=np.int64)
            end_out, end_heart = np.full(n_lines, -1, dtype=np.int64), np.zeros(n_lines, dtype=bool)
            _line_ends(end_out, end_heart, w1, np.arange(n_lines), reason)
            log_recs: list[dict] = []
            log_wait = (w1, self._wp_log_note(w1, np.arange(n_lines), reason, ret, disc, length, fights, log_n, armed, log_rooms))

            def log_flush():
                nonlocal log_wait
                lw, rec = log_wait
                if rec is not None:
                    rec["w"] = lw["v"][rec.pop("_rows")]
                    log_recs.append(rec)
                log_wait = (lw, None)
        # The second W at the one room close (module docs of that name): per line the W network's logit at its one room close
        # (the wave's ``wz`` at the closing row, read once the wave is resolved, as the log's W: ``wz_wait``), NaN at every
        # other line; each line's episode end where its close is one (the log's record, kept without it too).
        wnet = self.macro_w_net is not None
        if wnet:
            wz_line = np.full(n_lines, np.nan, dtype=np.float32)
            if not log:
                end_out, end_heart = np.full(n_lines, -1, dtype=np.int64), np.zeros(n_lines, dtype=bool)
                _line_ends(end_out, end_heart, w1, np.arange(n_lines), reason)
            c1 = np.flatnonzero((reason == ONE_ROOM) | (reason == AHEAD))
            wz_wait = (w1, c1, c1)

            # ``macro_w_net_pass="call"`` (module docs): no pass per wave; each closing line's row among the set's stored rows
            # (the wave's ``wz_kept``), their logits from the one pass after the last line has closed (`_w_net_call`).
            w_call = self.macro_w_net_pass == "call"
            wz_at = np.full(n_lines, -1, dtype=np.int64) if w_call else None

            def wz_flush():
                nonlocal wz_wait
                lw, rows, ls = wz_wait
                unpassed = "macro_w_net: a wave closed lines at a map selection screen that it did not pass through the W network"
                if len(rows) and w_call:
                    kept, base = lw.get("wz_kept", (rows[:0], 0))
                    at = np.searchsorted(kept, rows)
                    if (at >= len(kept)).any() or (kept[np.minimum(at, len(kept) - 1)] != rows).any():
                        raise RuntimeError(unpassed)
                    wz_at[ls] = base + at
                elif len(rows):
                    lw["v"]  # (the wave's one wait: its logits come with its values)
                    if "wz" not in lw:
                        raise RuntimeError(unpassed)
                    wz_line[ls] = lw["wz"][rows]
                wz_wait = (lw, rows[:0], ls[:0])
        # Under the step chain a fight's steps pay the combat turn cost, as the trainer's reward has it (the
        # macro chain's reward has none).
        charge = rollout and self.chains != "semi" and self.turn_cost > 0
        cur = w1
        idx = np.arange(n_lines)  # the line of each row of `cur`
        ply = 0
        while True:
            if log:  # (the wave's values are read just below either way: its one wait)
                log_flush()
            if wnet:
                wz_flush()
            sel = np.flatnonzero(reason[idx] == OPEN)
            if len(sel) == 0:
                break
            lines = idx[sel]
            # Out of combat (every line under combat_start, which never acts in a fight) a ply counts toward
            # the cap; a line at the cap there, or at the ceiling anywhere, takes the critic where it stands.
            ooc_now = (cur["turn"][sel] == 0) if rollout else np.ones(len(sel), dtype=bool)
            at_cap = ooc_now & (ooc_plies[lines] >= self.macro_max_plies)
            if wp_on:
                # The waypoint close (module docs): the rows at a waypoint recorded (the return, discount and W there: the
                # ceiling's fallback); a line at the cap closes there only at a MAP node (W there, as before), elsewhere it runs
                # on to the next MAP node (``cap`` there); one at the ceiling takes its last waypoint, or its rewards alone.
                m = wp_mark[sel]
                if m.any():
                    L = lines[m]
                    wp_ret[L], wp_disc[L], wp_v[L] = ret[L], disc[L], cur["v"][sel[m]]
                    wp_n[L] += 1
                if mapc:  # the fork close and the one room close (module docs): the cap never closes a line; the ceiling alone bounds it
                    at_cap = np.zeros(len(sel), dtype=bool)
                else:
                    at_map = ooc_now & (cur["kind"][sel] == self._map_code)
                    run_on = at_cap & ~at_map & ~to_map[lines]
                    to_map[lines[run_on]] = True
                    to_why[lines[run_on]] = CAP
                    at_cap = at_cap & at_map
            stop = at_cap | (length[lines] >= self.macro_ceiling)
            if stop.any():
                if q_line is None:
                    q_line = w1["q"].copy()
                while fresh:  # (the joined lines' wave-1 values first: a later close of theirs overwrites them)
                    wr, L = fresh.pop()
                    q_line[L] = wr["q"]
                s = np.flatnonzero(stop)
                q_line[lines[s]] = ret[lines[s]] + disc[lines[s]] * cur["v"][sel[s]]
                if wp_on:  # the ceiling under the waypoint close: the last waypoint passed, else the rewards alone
                    c = s[~at_cap[s]]
                    has = wp_n[lines[c]] > 0
                    L = lines[c[has]]
                    q_line[L] = wp_ret[L] + wp_disc[L] * wp_v[L]
                    f = c[~has]
                    q_line[lines[f]] = ret[lines[f]]
                    f = f[cur["turn"][sel[f]] > 0]
                    if "floor" in cur and len(f):  # (the floor refund at a loss in a fight, as the x0-free rule prices it)
                        q_line[lines[f]] += disc[lines[f]] * self.macro_rule.lost_value(cur["floor"][sel[f]])
                elif not self.w_at_x0:  # the x0-free critic has no combat-row domain: a line cut in a fight is its rewards alone
                    f = s[cur["turn"][sel[s]] > 0]
                    q_line[lines[f]] = ret[lines[f]]
                    if "floor" in cur and len(f):  # the floor refund: a loss there pays back the floors' credit (`lost_value`)
                        rule = self.macro_rule  # (the x0-free critic is the two chains': the macro lines' rule)
                        q_line[lines[f]] += disc[lines[f]] * rule.lost_value(cur["floor"][sel[f]])
                reason[lines[s]] = np.where(at_cap[s], CAP, CEILING)
                if wc:  # (a line the cap or the ceiling stops closes on the row it stands at: the last wave's)
                    self._wc_keep(g, sel[s], lines[s])
                go = np.flatnonzero(~stop)
                sel, lines, ooc_now = sel[go], lines[go], ooc_now[go]
                if len(sel) == 0:
                    break
            a = self._actions(cur)[sel]  # the argmax of the masked logits (the ply's one wait)
            if q_line is None:
                q_line = w1["q"].copy()
            while fresh:  # (a joined line's value at its own wave 1, as ``w1``'s rows give the others')
                wr, L = fresh.pop()
                q_line[L] = wr["q"]
            self._close_lines(closing, q_line)
            if armed is not None:  # (a map choice at a map selection screen: the line leaves its root's screen)
                armed[lines] = self._arm(armed[lines], cur["select"][sel], a)
            if wc:  # (the trail: the actions the open lines take from their rows of this wave)
                self._wc_note(g, lines, ply, actions=a)
            parent_v = cur["v"][sel]
            w = self._expand(cur["ids"][sel], a, _take(cur["h0"], sel), _take(cur["paid"], sel), parent_v, in_place=True,
                             split=rollout or len(sel) > MACRO_WHOLE_MAX, g=g, wave=("macro", ply + 1),
                             **({"parent_turn": cur["turn"][sel]} if charge else {}), **self._tax_kw(cur, sel, macro=True),
                             **self._key_kw(cur, sel, macro=True),
                             **({} if not wnet else {"w_floor": close_floor[lines]} if self.macro_ahead is not None else {"w_armed": armed[lines]}))
            length[lines] += 1
            ooc_plies[lines] += ooc_now
            fight_plies[lines] += ~ooc_now
            # An errored step says nothing: the parent's value at the parent's depth (t), its own
            # reward left out, as wave 1's error takes the root's value.
            at_parent = ret[lines] + disc[lines] * parent_v
            # r_t at gamma^t, then the leaf's value at gamma^(t + 1) (`disc` is gamma^t before the update).
            ret[lines] += disc[lines] * w["r"]
            disc[lines] = disc[lines] * self.gamma
            rs = self._close_reasons(w, in_fight[lines] if rollout else None, (fights[lines] >= nf) if nf > 1 else None)
            if at_eb is not None:
                at_eb[lines[(rs == FIGHT_END) & np.isin(w["room"], self._close_rooms)]] = True
            if wp_on:  # the waypoint close (module docs): the fight-end closes become runs to the next MAP node, the runs there close
                was = in_fight[lines].copy()
                if mapc:
                    # The fork close (module docs): the fight-end closes stay open, a MAP fork after N fights or a new act's
                    # closes; the one room close: the fight-end closes stay open, an armed line's first map selection screen closes.
                    inf = in_fight[lines]
                    fa = self._fork_close(rs, w, fights[lines], root_act[lines] if fork else None, inf,
                                          None if armed is None else armed[lines], None if close_floor is None else close_floor[lines])
                    in_fight[lines] = inf
                    fork_act[lines[fa]] = True
                else:
                    wp_plies[lines] += to_map[lines]
                    tm, tw, inf = to_map[lines], to_why[lines], in_fight[lines]
                    self._wp_close(rs, w, tm, tw, inf)
                    to_map[lines], to_why[lines], in_fight[lines] = tm, tw, inf
                wp_mark = (rs == OPEN) & self._wp_rows(w, was)
                wp_yp[lines[(rs == OPEN) & self._wp_yp(w, was)]] = True
                wp_yp[lines[(rs == OPEN) & (w["turn"] == 0) & (w["kind"] == self._map_code)]] = False
            if rollout:  # a fight's decision a line plays on at: in the fight from here (a new one where it was not)
                if nf > 1:  # a fight before the N-th over: the line goes on out of combat, toward the next fight
                    over = (rs == OPEN) & in_fight[lines] & (w["turn"] == 0) & ~np.isin(w["kind"], self.combat_codes)
                    in_fight[lines[over]] = False
                enter = (rs == OPEN) & np.isin(w["kind"], self.combat_codes) & (w["turn"] > 0) & ~in_fight[lines]
                in_fight[lines[enter]] = True
                fights[lines[enter]] += 1
            if log:  # the waypoint log: this wave's MAP rows (W there at the next ply, or after the loop), the lines' ends
                log_wait = (w, self._wp_log_note(w, lines, rs, ret, disc, length, fights, log_n, armed, log_rooms))
                _line_ends(end_out, end_heart, w, lines, rs)
            if wnet:  # the second W: this wave's one room closes (their logits at the next ply, or after the loop), the lines' ends
                c1 = np.flatnonzero((rs == ONE_ROOM) | (rs == AHEAD))
                wz_wait = (w, c1, lines[c1])
                if not log:
                    _line_ends(end_out, end_heart, w, lines, rs)
            c = np.flatnonzero(rs != OPEN)
            if wc:
                self._wc_keep(g, c, lines[c])
                self._wc_note(g, lines, ply + 1)  # (the trail: the rows after this ply's steps)
            closing = ("combat_start", w, c, lines[c], ret[lines[c]], disc[lines[c]], at_parent[c])
            reason[lines[c]] = rs[c]
            if join is not None:
                got = join(w, lines, rs)
                if got is not None:
                    # Lines that start now (docs above): their state from their own root wave, as wave 1 made the others'
                    # (the return, the close reasons with the close rule's turn, the fight entered, the waypoint mark, the
                    # episode's end; the counts stay 0, the discount gamma, the plies 1), then their rows join this ply's.
                    wj, J = got
                    w1["err"][J] = wj["err"]
                    ret[J] = wj["r"]
                    rsj = self._close_reasons(wj, np.zeros(len(J), dtype=bool) if rollout else None)
                    infj = np.zeros(len(J), dtype=bool)
                    if rollout:
                        enter = (rsj == OPEN) & np.isin(wj["kind"], self.combat_codes) & (wj["turn"] > 0)
                        infj |= enter
                        fights[J] = enter
                    if wp_on:
                        if mapc:
                            fa = self._fork_close(rsj, wj, fights[J], root_act[J] if fork else None, infj, None if armed is None else armed[J])
                            fork_act[J[fa]] = True
                        wp_mark = np.concatenate([wp_mark, (rsj == OPEN) & self._wp_rows(wj, np.zeros(len(J), dtype=bool))])
                    in_fight[J] = infj
                    reason[J] = rsj
                    if wnet or log:
                        _line_ends(end_out, end_heart, wj, J, rsj)
                    fresh.append((wj, J))
                    w = self._ow_merge(w, wj, g, self.g_ow)
                    lines = np.concatenate([lines, J])
                    if wnet:  # (the merged wave's one room closes: their logits at the next ply, or after the loop)
                        c1 = np.flatnonzero(reason[lines] == ONE_ROOM)
                        wz_wait = (w, c1, lines[c1])
            cur = w
            idx = lines
            ply += 1
            yield
        if q_line is None:  # no ply ran: wave 1's values (the line set's one wait)
            q_line = w1["q"].copy()
        while fresh:
            wr, L = fresh.pop()
            q_line[L] = wr["q"]
        self._close_lines(closing, q_line)
        self._macro_line_counts = (fight_plies, fights, in_fight)
        self._macro_line_eb = at_eb
        self._macro_line_wp = (wp_plies, wp_n, wp_yp) if wp_on else None
        self._macro_line_fork = fork_act if fork else None
        self._macro_line_wplog = self._macro_line_end = None
        if log:
            log_flush()
            self._macro_line_wplog = _wp_log_table(log_recs)
            self._macro_line_end = (end_out, end_heart)
        self._macro_line_wz = None
        if wnet:
            wz_flush()
            if w_call:  # the set's one pass through the W network: every stored row, each closing line's its own
                z = self._w_net_call(g)
                has = wz_at >= 0
                wz_line[has] = z[wz_at[has]]
            self._macro_line_wz = wz_line
            self._macro_line_end = (end_out, end_heart)
        return q_line, length, reason

    def _wp_log_note(self, w: dict, at: np.ndarray, rs: np.ndarray, ret: np.ndarray, disc: np.ndarray, length: np.ndarray,
                     fights: np.ndarray, seen: np.ndarray, armed: np.ndarray, rooms: np.ndarray) -> dict | None:
        """The waypoint log's records of one macro wave, less W (module docs "The waypoint log"; both walkers): the wave's
        rows standing at a MAP decision (``wp_rows``, set by `_expand`), each a row its line stands at. ``at``: per
        row of the wave its line's index into the walker's per-line arrays ``ret``, ``disc``, ``length``, ``fights`` (as the
        ply left them: this wave's reward, discount and ply counted), ``armed`` (whether the line has taken a travel since it
        last stood at a map selection screen, or stood at none from a root that was none: `_arm`, the ply's action counted),
        ``seen`` (the MAP rows logged per line so far, advanced here: the record's ``node``) and ``rooms`` (the map selection
        screens the line stood at while armed, advanced here: the record's ``room``, 0 at a row that is none and at a screen
        the line stands at again after a potion verb there); ``rs`` the rows' close reasons after the close rule's turn. Returns the
        records (``line`` holding ``at``'s value, for the caller to map; ``floor`` each row's floor, the wave's ``floor_at``;
        ``_rows`` the wave's rows, whose ``v`` is the records' ``w`` once the wave is resolved), or None when the wave has no
        such row."""
        rows = w["wp_rows"]
        if len(rows) == 0:
            return None
        L = at[rows]
        seen[L] += 1
        select = w["select"][rows]
        counts = select & armed[L]
        rooms[L] += counts
        obs = w.get("wp_obs")
        return {"line": L.astype(np.int64), "node": seen[L].copy(), "room": np.where(counts, rooms[L], 0), "select": select,
                "plies": length[L].copy(), "ret": ret[L].copy(), "disc": disc[L].copy(), "fights": fights[L].copy(),
                "closed": rs[rows] != OPEN, "obs": np.full(len(rows), -1, dtype=np.int64) if obs is None else obs,
                "floor": w["floor_at"][rows], "_rows": rows}

    def searched(self, ring: dict[str, np.ndarray], slot: int) -> np.ndarray:
        """Which envs at ring slot ``slot`` the mask lets search (bool ``[N]``): those whose
        decision kind is in ``kinds`` (never MATCH_GAME's: module docs "The decision-kind mask").
        The forced rows among them act by the policy even so (`forced`, `unsearched_rows`)."""
        return np.isin(ring["scalars"][slot][:, self.col_kind], self.kinds)

    def forced(self, mask: np.ndarray) -> np.ndarray:
        """The forced rows of a call (bool ``[N]``; module docs "The forced rows"): under the env's afterstate nodes
        (`forced_rows`), the rows with at most one legal action beyond the potion verbs; all False when the config turns the nodes off."""
        legal = np.asarray(mask) != 0
        if not self.forced_rows:
            return np.zeros(len(legal), dtype=bool)
        return legal[:, ~self._potion_verbs].sum(1) <= 1

    def unsearched_rows(self) -> np.ndarray | None:
        """The rows of the last call whose kind is searched but whose target is the policy's own (bool ``[N]``; None when
        there are none): the roots the determinizer refused (``last_unsearched``) and the forced rows (``last_forced``).
        `ppo.searched_rows` and critic_rows' lookahead trace take them out of the searched rows."""
        u, f = self.last_unsearched, self.last_forced
        if f is None or not f.any():
            return u
        return f if u is None else (u | f)

    def _pool_clear(self) -> None:
        """Releases the pool, first noting the slots the call holds (its peak so far: a call's
        slots only grow until the pool is cleared) for ``last``'s pool accounting (`improve`): the live
        slots (``pool_live``; ``pool_len`` counts released ids too, since the per-slot release of
        2026-10-24, and equals it where nothing was released)."""
        live = getattr(self.env, "pool_live", None)
        self._pool_peak = max(self._pool_peak, self.env.pool_len if live is None else live)
        self.env.pool_clear()

    @torch.no_grad()
    def improve(
        self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, skip: np.ndarray | None = None
    ) -> torch.Tensor:
        """The improved scores ``l + sigma(q)`` of every env at ring slot ``slot`` (``NEG`` where
        illegal): ``ml`` are the masked logits and ``v_root`` the values of the roots. Softmax
        them for the policy target; sample or argmax ``last_act_score`` to act (the acting score:
        these scores themselves, the same tensor, unless ``macro_act_temp`` gives the macro roots
        their own, module docs "The rollout leaf, the ply accounting and the prior temperature";
        the combat rows' and every unsearched row's are these). An env outside the decision-kind
        mask (`searched`) keeps its row of ``ml``, as does an out-of-combat root that could not be
        determinized (``last_unsearched``) and a row of ``skip`` (bool ``[N]``: rows taken out of
        the search's roots, an evaluation's finished envs; module docs "The skip mask"; None, the
        default: none, the search of before bit for bit), which no line set (combat or macro)
        roots and ``last["skipped_finished"]`` counts. Combat roots are searched with ``horizon``,
        out-of-combat ones with the combat-start horizon (module docs). ``last`` gets the pool's
        accounting too (module docs "Combat lines step in place"): ``pool_slots`` (the slots the
        call held, its peak), ``pool_slots_max`` (the same, aggregated by its maximum) and
        ``pool_capacity_max`` (the slots that exist, live or spare: the pool's memory in slots).
        ``last_root_value`` gets the improved policy's value at each searched root, NaN elsewhere
        (module docs "The improved root value").
        With an ``expert`` (module docs "Expert iteration on a slice of roots") the expert search
        then runs on a random fraction of the searched roots and its rows replace theirs
        (``last_expert_rows``; ``last``'s ``expert/*``). With the staged macro search (``macro_staged``; module docs "The
        staged macro search") the call above is its stage 1 and the returned scores, `q_legal`, ``last_macro`` and
        ``last_root_value`` stay stage 1's; `Staged.run` then screens and confirms the roots it sends and
        ``last_act_score`` holds the acting rows (a macro root's: the policy's own row unless a switch is confirmed, then
        the confirmation's scores over its two options; ``last``'s ``staged/*``; the target's statistics and
        ``last_root_value`` describe stage 1, not the play). Under the combat charges the tracker must have observed ``slot``
        (`combat_charges.CombatCharges.check` raises otherwise: a fight the lines would price at nothing)."""
        if self.charges is not None:
            self.charges.check(ring, slot)
        if getattr(self, "potion_tax", 0.0):  # the hallway potion tax: its tracker must have observed slot (its roots' flags)
            self.tax_fights.check(ring, slot)
        self._pool_peak = 0
        self._reset_paid()
        skipped = None
        if skip is not None:
            skip = np.asarray(skip, dtype=bool)
            if skip.shape != (self.n,):
                raise ValueError(f"skip must be a bool mask of shape ({self.n},), not {skip.shape}")
            # The rows the mask takes out of the search: those it would have searched (in ``kinds``, a legal action).
            skipped = int((skip & self.searched(ring, slot) & (ring["mask"][slot] != 0).any(1)).sum())
            if not skip.any():
                skip = None  # nothing to skip: the search of before, exactly
        score = self._improve_call(ring, slot, ml, v_root, skip)
        if skipped is not None:
            self.last["skipped_finished"] = float(skipped)
        self._paid_stats(self.last)  # this call's paying line steps and FORFEIT closes (the expert's: expert/...)
        self.last_expert_rows = None
        if self.expert is not None:  # the expert's search on its slice of this call's roots, its rows replacing theirs
            score = self.expert.run(ring, slot, ml, v_root, score)  # (and in `last_act_score` under the acting temperature)
        if self.staged is not None:  # the staged macro search: this call was its stage 1; the later stages, then the acting rows
            self.last_act_score = self.staged.run(ring, slot, ml, v_root, score)
        elif not self._act_split:  # the acting score is the target score, the returned tensor itself (the expert's rows in)
            self.last_act_score = score
        # The pool's accounting, after the expert's search (its slots grow the pool's capacity; the regular call's peak is its own).
        # Under the staged macro search ``pool_slots`` stays stage 1's call's and ``pool_slots_max`` is the call's peak over
        # the stages (each holds the pool alone: ``staged/pool_slots_max`` the later stages').
        cap = getattr(self.env, "pool_capacity", None)
        self.last.update({"pool_slots": float(self._pool_peak),
                          "pool_slots_max": float(max(self._pool_peak, self.last.get("staged/pool_slots_max", 0.0))),
                          **({"pool_capacity_max": float(cap)} if cap is not None else {})})
        return score

    def _reset_paid(self) -> None:
        """The per-call counters of the line steps that paid the elite bonus, the potion tax, the key and boss bonuses, and of
        the macro lines a FORFEIT end closed, at 0 (`improve`'s start; the flush's, `flush_async`)."""
        self._elite_paid = self._tax_paid = self._key_paid = self._boss_paid = self._forfeit_closed = 0

    def _paid_stats(self, stats: dict) -> None:
        """The counters of `_reset_paid` into ``stats``, each where its setting is on: ``elite_bonus_rows`` (the annealed elite
        bonus), ``potion_tax_rows`` (the hallway potion tax), ``key_bonus_rows`` and ``boss_bonus_rows`` (the key and boss
        bonuses) and ``macro/closed_forfeit`` (the env's key forfeit: the macro lines a FORFEIT end closed, module docs "The key
        forfeit"); `improve`'s ``last`` and the flush's dict (`flush_async`)."""
        if getattr(self, "elite_bonus", 0.0):
            stats["elite_bonus_rows"] = float(self._elite_paid)
        if getattr(self, "potion_tax", 0.0):
            stats["potion_tax_rows"] = float(self._tax_paid)
        if getattr(self, "key_bonus", None) is not None:
            stats["key_bonus_rows"] = float(self._key_paid)
        if getattr(self, "boss_bonus", None) is not None:
            stats["boss_bonus_rows"] = float(self._boss_paid)
        if self.key_forfeit:
            stats["macro/closed_forfeit"] = float(self._forfeit_closed)

    @property
    def _act_split(self) -> bool:
        """Whether the macro roots' acting score differs from their target score: ``macro_act_temp`` set and other than
        ``macro_prior_temp`` (module docs "The rollout leaf, the ply accounting and the prior temperature": the acting rows
        ``l / T_act + beta q``), or, under ``macro_async``, set and other than 1 (the enqueued rows act by ``ml / T_act``,
        T_act equal to T included: there is no target to act by; module docs "The asynchronous macro search"). False:
        ``last_act_score`` is `improve`'s returned tensor itself."""
        if self._async is not None:
            return self.macro_act_temp is not None and self.macro_act_temp != 1.0
        if self.macro_act_temp is None:
            return False
        return self.macro_act_temp != self.macro_prior_temp

    def _act_rows(self, ml_rows: torch.Tensor, legal: torch.Tensor, q_m: torch.Tensor) -> torch.Tensor:
        """The macro roots' acting rows of a lockstep call under `_act_split` (module docs "The rollout leaf, the ply accounting
        and the prior temperature"): ``l / T_act + beta * q_m`` on the legal options (``T_act`` the acting temperature), ``l``
        itself (``NEG`` where illegal) elsewhere."""
        T = self.macro_act_temp
        prior = ml_rows if T == 1.0 else ml_rows / T
        return torch.where(legal, prior + self.macro_beta * q_m, ml_rows)

    def _cut_q(self, q_m: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """The macro roots' q as their target and acting scores read it (module docs "The macro cutoff (delta)"): ``q_m``
        itself at delta 0 (the same tensor: the search of before), else q~, ``q_max`` (the row's largest finite legal q) at
        every legal option within ``macro_delta`` of it and ``q_m`` elsewhere (the illegal options' entries and a NaN are
        untouched; a row with no finite legal q is left whole). ``q_m`` ``[R, 256]``, ``legal`` bool ``[R, 256]``."""
        if self.macro_delta == 0.0:
            return q_m
        q_max = q_m.masked_fill(~legal | q_m.isnan(), float("-inf")).amax(-1, keepdim=True)
        near = legal & torch.isfinite(q_max) & (q_max - q_m <= self.macro_delta)
        return torch.where(near, q_max, q_m)

    def _delta_stats(self, stats: dict, ml_rows: torch.Tensor, prior_rows: torch.Tensor, score_rows: torch.Tensor,
                     act_rows: torch.Tensor | None) -> None:
        """The macro cutoff's readouts (module docs "The macro cutoff (delta)"), written at every delta over a call's macro
        roots: ``macro/moved_sum``, the roots whose target moved off the tempered prior (TV(softmax(score), softmax(l / T))
        >= 1e-3; ``prior_rows`` the score's own prior rows, ``l / T``, so a temperature's pull is not counted as the q's), and
        with ``act_rows`` (lockstep's acting rows) ``macro/override_sum``, the roots whose acting argmax differs from the
        prior's (``ml_rows``' argmax: temperature-invariant); one host read for both."""
        tv = 0.5 * (torch.softmax(score_rows, -1) - torch.softmax(prior_rows, -1)).abs().sum(-1)
        parts = [(tv >= 1e-3).sum()]
        if act_rows is not None:
            parts.append((act_rows.argmax(-1) != ml_rows.argmax(-1)).sum())
        vals = torch.stack(parts).tolist()
        stats["macro/moved_sum"] = float(vals[0])
        if act_rows is not None:
            stats["macro/override_sum"] = float(vals[1])

    def q_legal(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The last call's root actions' ``q`` and legal mask, ``[N, 256]`` each (the combat roots' and, with an
        out-of-combat kind searched, the macro roots' ``q_bar``; zeros where no root was expanded)."""
        if self._qlegal is None:
            z = torch.zeros((self.n, int(self.schema["mask"].shape[0])), device=self.device)
            return z, torch.zeros_like(z, dtype=torch.bool)
        return self._qlegal

    def _improve_call(
        self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, skip: np.ndarray | None = None,
        options: np.ndarray | None = None,
    ) -> torch.Tensor:
        """`improve`'s search (its docs), the pool's accounting aside. ``skip`` (None, or a mask
        with a row set) joins the out-of-combat roots in `_improve_gen`'s ``exclude`` and leaves
        the macro roots: the skipped rows keep ``ml`` as an excluded row does. ``options`` (None, the default: every legal
        option of every macro root, the search of before bit for bit; else bool ``[N, 256]``; module docs "The staged macro
        search", whose later stages call this with it): **the option mask**: a macro root expands its legal options the
        mask holds and no other, on the worlds the unmasked call would give them (the call's draw is the same, ``(N,
        macro_k)`` whatever the mask), so an option's lines are the unmasked call's and, with a policy that is a function
        of the row alone, so are its values. Everything the call reports of a macro root is then over those options: its
        row of the returned score holds ``l / T + macro_beta * q`` at them and ``ml`` at its other legal options (they
        were not searched: a caller that acts by the row masks them, as `Staged` does), `q_legal`'s mask and
        ``last_macro``'s ``expand`` are the masked set, the improved root value is over it. The combat roots are not
        touched by the mask. Refused, by name: a macro root none of whose legal options the mask holds (the caller's
        ``skip`` takes such a row out); beside ``macro_one_world``, ``macro_world_check``, the adaptive expansion
        (``macro_k_max``) and ``macro_async`` (not built beside them: no stage that passes a mask runs them); without an
        out-of-combat kind searched."""
        if options is not None:
            options = np.asarray(options, dtype=bool)
            if options.shape != tuple(ring["mask"][slot].shape):
                raise ValueError(f"options (the macro roots' option mask) must be bool of shape {tuple(ring['mask'][slot].shape)}, "
                                 f"not {options.shape}")
            other = ("macro_one_world" if self.macro_one_world else "macro_world_check" if self.macro_world_check else
                     f"macro_k_max {self.macro_k_max}" if self.macro_k_max else "macro_async" if self._async is not None else None)
            if other is not None:
                raise ValueError("an option mask (the macro roots' options restricted: the staged macro search's later stages) "
                                 f"is not built beside {other}")
            if self.macro_kinds is None:
                raise ValueError("an option mask restricts the out-of-combat roots' options: kinds names no out-of-combat kind")
        self._roots(v_root)  # the roots' values on their way to the host: the lines' fallback (speed track C2)
        self._root_logits_d2h(ml)  # with an expansion on, the roots' logits too: its rules' prior (`_root_logits`)
        if self.macro_kinds is None:  # no out-of-combat kind searched: the combat search alone, as before stage 3
            if self.refused_surrogate:
                self.last_unsearched = np.zeros(self.n, dtype=bool)
            score = self._improve(ring, slot, ml, v_root, skip)
            qfull, legal = self._combat if self._combat is not None else (torch.zeros_like(ml), torch.zeros_like(ml, dtype=torch.bool))
            self.last_root_value = self._root_value(score, qfull, legal)
            self._qlegal = self._combat
            self.last_act_score = score  # no macro root: the acting score is the target's
            if self.macro_act_temp is not None and "agreement" in self.last:
                self.last["act_agreement"] = self.last["agreement"]
            return score
        if self._async is not None:  # the asynchronous macro search (module docs): the macro roots enqueued, their rows the policy's
            return self._improve_async(ring, slot, ml, v_root, skip)
        t0 = time.perf_counter()
        # K seeds per env and call, drawn whatever the roots are, so a call's seeds never depend
        # on the calls before it.
        seeds = self.macro_rng.integers(0, 1 << 63, (self.n, self.macro_k), dtype=np.uint64)
        mask = ring["mask"][slot]
        kinds = ring["scalars"][slot][:, self.col_kind]
        macro = np.isin(kinds, self.macro_kinds) & (mask != 0).any(1)
        if skip is not None:  # skipped rows: neither macro roots nor combat ones (`improve`)
            macro &= ~skip
        # The forced rows (module docs "The forced rows"): the afterstate nodes' one-action rows act by the policy, roots
        # of no line set.
        forced = macro & self.forced(mask)
        macro &= ~forced
        if options is not None:  # the option mask: every macro root keeps a legal option under it
            none = np.flatnonzero(macro & ~((mask != 0) & options).any(1))
            if len(none):
                raise ValueError(f"the option mask holds no legal option of the macro roots at envs {none[:8].tolist()} "
                                 f"({len(none)} in all): take such rows out with skip")
        self.last_forced = forced
        self.last_unsearched = np.zeros(self.n, dtype=bool)
        self.last_macro = None
        self._macro_valued = None  # `_macro_gen` sets it with its roots (`_root_value`)
        # The macro lines and the combat lines interleave (`_interleave`): the macro set first, so
        # its set-up's host syncs meet an idle GPU; its own line set after the combat ones.
        mstats: dict[str, float] = {}
        t1 = time.perf_counter()
        exclude = (macro | forced) if skip is None else (macro | forced | skip)
        gens = [self._improve_gen(ring, slot, ml, v_root, exclude=exclude, clear=False)]
        if macro.any():
            gens.insert(0, self._macro_gen(ring, slot, ml, v_root, np.flatnonzero(macro), seeds, mstats, g=self.groups, clear=False,
                                           **({} if options is None else {"options": options})))
        times, alone = [0.0] * len(gens), [0.0] * len(gens)
        out = _run(_interleave(gens, times, alone))
        self._sync("improve_diag")
        self._pool_clear()
        score, found = out[-1], (out[0] if macro.any() else None)
        stats, combat = {**self.last, **mstats}, self._combat
        legal = torch.zeros_like(ml, dtype=torch.bool) if combat is None else combat[1]
        qfull = torch.zeros_like(ml) if combat is None else combat[0]
        valued = None  # the macro roots' options with a searched q (`_root_value`)
        act = None  # the acting score where it differs from the target's (the acting temperature, module docs)
        if found is not None:  # the out-of-combat rows' scores (out of place: `score` may be `ml` itself)
            envs, q_m, legal_m = found
            envs_t = self._to_dev(envs)
            valued = (envs_t, legal_m if self._macro_valued is None else self._macro_valued)  # None: every legal option
            # l / T + beta * q on the legal options (the prior temperature, module docs; T 1: l itself, the score of before);
            # q~ in q's place under the macro cutoff (module docs "The macro cutoff (delta)"; delta 0: q_m itself), in the
            # target and the acting rows alike; ``qfull`` (`q_legal`) and the root value keep the raw q.
            prior = ml[envs_t] if self.macro_prior_temp == 1.0 else ml[envs_t] / self.macro_prior_temp
            q_t = self._cut_q(q_m, legal_m)
            if self._act_split:  # the acting rows, l / T_act + beta * q, built as the target's (a where on the mask) on the
                # combat search's scores (every row but the macro roots' is the target's)
                act = score.index_put((envs_t,), self._act_rows(ml[envs_t], legal_m, q_t))
            score = score.index_put((envs_t,), torch.where(legal_m, prior + self.macro_beta * q_t, ml[envs_t]))
            qfull = qfull.index_put((envs_t,), q_m)
            legal = legal.index_put((envs_t,), legal_m)
            self._delta_stats(stats, ml[envs_t], prior, score[envs_t], (score if act is None else act)[envs_t])
        self._qlegal = (qfull, legal)  # both classes' root actions (`q_legal`: the expert's diagnostics)
        t2 = time.perf_counter()
        rows = legal.any(-1)
        if bool(rows.any()):
            p_old = torch.softmax(ml, -1)
            p_new = torch.softmax(score, -1)
            q0 = torch.where(legal, qfull, torch.zeros_like(qfull))
            gain = ((p_new - p_old) * q0).sum(-1)
            if found is not None:  # the diagnostics over every searched row, the out-of-combat ones included
                stats["q_gain"] = float(gain.mean())
                stats["agreement"] = float((ml.argmax(-1) == score.argmax(-1)).float().mean())
                stats["target_entropy"] = float(
                    -(p_new * torch.log(p_new.clamp_min(1e-12))).masked_fill(~legal, 0.0).sum(-1).mean()
                )
            # Per searched decision kind: the roots and their q_gain.
            kind_t = self._to_dev(kinds.astype(np.int64))
            n_kinds = len(self.kind_names)
            roots = torch.bincount(kind_t[rows], minlength=n_kinds).cpu().numpy()
            gains = torch.bincount(kind_t[rows], weights=gain[rows].double(), minlength=n_kinds).cpu().numpy()
            for code in np.flatnonzero(roots):
                stats[f"kind/{self.kind_names[code]}/roots"] = float(roots[code])
                stats[f"kind/{self.kind_names[code]}/q_gain_sum"] = float(gains[code])
        if self.macro_act_temp is not None and "agreement" in stats:  # the acting argmax's agreement, over agreement's rows
            stats["act_agreement"] = (stats["agreement"] if act is None
                                      else float((ml.argmax(-1) == act.argmax(-1)).float().mean()))
        # The whole interleave (both line sets: ``macro/s`` predates the split and keeps its
        # meaning), then each line set's turns in it (its pool calls, bookkeeping and waits for its
        # own leaves) and the macro set's turns after the combat sets ended.
        stats["macro/s"] = t2 - t1
        stats["macro/total_s"] = time.perf_counter() - t0
        stats["lines/macro_s"] = times[0] if macro.any() else 0.0
        stats["lines/macro_tail_s"] = alone[0] if macro.any() else 0.0
        stats["lines/combat_s"] = times[-1]
        self.last = finish_stats(stats)
        if self.forced_rows:
            self.last["macro/forced_rows"] = float(forced.sum())
        # The improved root value of the policy that acts (module docs "The improved root value"): the acting score's.
        self.last_root_value = self._root_value(score if act is None else act, qfull, legal, valued)
        self.last_act_score = score if act is None else act
        return score

    def _root_value(
        self, score: torch.Tensor, qfull: torch.Tensor, legal: torch.Tensor, valued: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """The call's improved root value (module docs "The improved root value"; `improved_value`) from its final
        scores (the acting score under the acting temperature: the policy that acts) and the per-option values they were
        built from, over each searched row's options **with a searched q**:
        ``legal`` without the combat roots the determinizer refused (`_improve_gen`'s ``_refused``: their rows of
        ``legal`` are set, their ``qfull`` 0: NaN), without the combat root actions all of whose wave-1 children errored
        (``_errored``), and at the macro roots ``valued`` (``(envs_t, options [R, 256])``: expanded, not every line errored).
        The scores themselves (the policy's target) are not touched."""
        false = torch.zeros((), dtype=torch.bool, device=legal.device)
        if self._refused is not None:
            legal = legal.index_put((self._to_dev(self._refused),), false)
        if self._errored is not None:
            pe, ae = self._h2d(torch.long, *self._errored)
            legal = legal.index_put((pe, ae), false)
        if valued is not None:
            legal = legal.index_put((valued[0],), valued[1])
        return improved_value(score, qfull, legal)

    # -- the asynchronous macro search (module docs "The asynchronous macro search") ----------------------------------------
    def _improve_async(
        self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, skip: np.ndarray | None = None
    ) -> torch.Tensor:
        """`_improve_call` under ``macro_async`` (module docs "The asynchronous macro search"): the call's out-of-combat roots
        are enqueued (`MacroAsync.enqueue`: `_macro_setup` and wave 1, as `_macro_gen` begins), the combat search runs as before
        (`_improve_gen`, the macro rows excluded) interleaved with the engine's waves over every open line (`MacroAsync.gen`),
        and the combat sets' slots are released at the end (`_release_combat`) in place of the pool's clear. The returned
        score is the combat search's with the macro rows at ``ml`` (an enqueued root acts by the policy; a refused one as
        before); ``last_act_score`` gives the enqueued rows ``ml / T_act`` on their legal options under ``macro_act_temp`` set
        and not 1 (T_act equal to T included: lockstep acts by the target then, which does not exist here);
        ``last_root_value`` is NaN at the macro rows (their value comes with their record); ``last_macro`` is None;
        ``last`` holds the enqueue's, the roots finalized this call's and the engine's diagnostics."""
        eng = self._async
        t0 = time.perf_counter()
        self._combat_slots = []
        # K seeds per env and call, drawn whatever the roots are, so a call's seeds never depend on the calls before it (and
        # the stream advances as in lockstep).
        seeds = self.macro_rng.integers(0, 1 << 63, (self.n, self.macro_k), dtype=np.uint64)
        mask = ring["mask"][slot]
        kinds = ring["scalars"][slot][:, self.col_kind]
        macro = np.isin(kinds, self.macro_kinds) & (mask != 0).any(1)
        if skip is not None:  # skipped rows: neither macro roots nor combat ones (`improve`)
            macro &= ~skip
        # The forced rows (module docs "The forced rows"): the afterstate nodes' one-action rows act by the policy, roots
        # of no line set.
        forced = macro & self.forced(mask)
        macro &= ~forced
        self.last_forced = forced
        self.last_unsearched = np.zeros(self.n, dtype=bool)
        self.last_macro = None
        self._macro_valued = None
        mstats: dict[str, float] = {}
        eng.begin_call()
        enq = eng.enqueue(ring, slot, ml, v_root, np.flatnonzero(macro), seeds, mstats) if macro.any() else None
        t1 = time.perf_counter()
        exclude = (macro | forced) if skip is None else (macro | forced | skip)
        # The combat set first, so its wave 1 is queued behind the enqueue's while the engine's first turn waits for the latter.
        gens = [self._improve_gen(ring, slot, ml, v_root, exclude=exclude, clear=False)]
        if eng.active():
            gens.append(eng.gen(budget=True))
        times, alone = [0.0] * len(gens), [0.0] * len(gens)
        out = _run(_interleave(gens, times, alone))
        self._sync("improve_diag")
        self._release_combat()
        score = out[0]
        stats, combat = {**self.last, **mstats}, self._combat
        legal = torch.zeros_like(ml, dtype=torch.bool) if combat is None else combat[1]
        qfull = torch.zeros_like(ml) if combat is None else combat[0]
        self._qlegal = (qfull, legal)  # the combat roots' alone: the macro roots' q comes with their records
        t2 = time.perf_counter()
        rows = legal.any(-1)
        if bool(rows.any()):  # per searched decision kind: the combat roots and their q_gain (the macro kinds' come with the finalize)
            p_old = torch.softmax(ml, -1)
            p_new = torch.softmax(score, -1)
            gain = ((p_new - p_old) * torch.where(legal, qfull, torch.zeros_like(qfull))).sum(-1)
            kind_t = self._to_dev(kinds.astype(np.int64))
            n_kinds = len(self.kind_names)
            roots = torch.bincount(kind_t[rows], minlength=n_kinds).cpu().numpy()
            gains = torch.bincount(kind_t[rows], weights=gain[rows].double(), minlength=n_kinds).cpu().numpy()
            for code in np.flatnonzero(roots):
                stats[f"kind/{self.kind_names[code]}/roots"] = float(roots[code])
                stats[f"kind/{self.kind_names[code]}/q_gain_sum"] = float(gains[code])
        if self.macro_act_temp is not None and "agreement" in stats:  # (no acting row differs from the target's but the enqueued)
            stats["act_agreement"] = stats["agreement"]
        act = None
        if enq is not None and self._act_split:
            # The enqueued roots act by ml / T_act on their legal options (module docs): whenever the acting temperature is set
            # and not 1 (`_act_split`'s rule under the flag), T_act equal to T included: lockstep acts by the target then; here
            # there is none to act by.
            envs_t, legal_m = enq
            act = score.index_put((envs_t,), torch.where(legal_m, ml[envs_t] / self.macro_act_temp, ml[envs_t]))
        i_m = len(gens) - 1 if len(gens) > 1 else None
        stats["macro/s"] = t2 - t1
        stats["macro/total_s"] = time.perf_counter() - t0
        stats["lines/macro_s"] = times[i_m] if i_m is not None else 0.0
        stats["lines/macro_tail_s"] = alone[i_m] if i_m is not None else 0.0
        stats["lines/combat_s"] = times[0]
        stats.update(eng.call_stats())
        self.last = finish_stats(stats)
        if self.forced_rows:
            self.last["macro/forced_rows"] = float(forced.sum())
        self.last_root_value = self._root_value(score, qfull, legal)  # NaN at the macro rows: no legal row of theirs is in `legal`
        self.last_act_score = score if act is None else act
        return score

    def _release_combat(self) -> None:
        """Under ``macro_async``, the call's combat sets' slots (the roots, the wave-1 children, the expansion's) released
        (`MacroAsync.release`) in place of `_pool_clear`, which would free the engine's open lines too; the pool's accounting
        (``pool_slots``) reads the live slots first, as `_pool_clear` does."""
        self._pool_peak = max(self._pool_peak, self.env.pool_live)
        ids = self._combat_slots
        self._combat_slots = []
        if ids:
            self._async.release(np.concatenate(ids))

    def drain_async(self) -> list["AsyncRoot"]:
        """The macro roots finalized since the last drain (module docs "The asynchronous macro search"; `AsyncRoot`, cohort by
        cohort in finalize order, each cohort's roots ascending by env), cleared here. Empty without ``macro_async``."""
        if self._async is None:
            return []
        out, self._async.done = self._async.done, []
        return out

    def flush_async(self) -> dict[str, float]:
        """Runs every open macro line to its end and finalizes every root (the window's end: one tail per update), then clears
        the pool (nothing of the engine's is open; the records wait in `drain_async`). Returns the flush's diagnostics (the
        roots finalized in it, as a call's ``last`` holds them; its waves' paying line steps and FORFEIT closes, `_paid_stats`;
        and ``async/flush_s``, its seconds: the trainer accumulates the dict as a call's, so per update it is divided by the
        window's steps like every time)."""
        if self._async is None:
            raise RuntimeError("flush_async needs macro_async=True")
        t0 = time.perf_counter()
        eng = self._async
        eng.begin_call(advance=False)
        self._reset_paid()  # the flush's waves pay and close as a call's do: counted into its dict, not the next call's
        _run(eng.gen(budget=False))
        if eng.cohorts or eng.fresh or eng.pending is not None or eng.open.n:
            raise RuntimeError(f"flush_async left work open: {len(eng.cohorts)} cohorts, {len(eng.fresh)} fresh, {eng.open.n} lines")
        self._pool_clear()
        stats = eng.call_stats()
        self._paid_stats(stats)
        stats["async/flush_s"] = time.perf_counter() - t0
        return finish_stats(stats)

    def async_open(self) -> tuple[int, int]:
        """``(lines, rows)`` the engine holds: the lines of every cohort not yet finalized (open or closed) and the open lines
        (the rows of its next wave); ``(0, 0)`` without ``macro_async`` and after a flush."""
        if self._async is None:
            return 0, 0
        return self._async.held_lines(), self._async.open.n

    def _improve(
        self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, exclude: np.ndarray | None = None
    ) -> torch.Tensor:
        """`_improve_gen` run to its end."""
        return _run(self._improve_gen(ring, slot, ml, v_root, exclude))

    def hard_rows(self, scalars: np.ndarray) -> np.ndarray:
        """The combat search by room (module docs): which rows of a ``scalars`` table ``[N, C]`` are hard roots by their own
        row, bool ``[N]``: a fight's room (``room_kind``) in `HARD_ROOMS` (ELITE, BOSS: the burning elite's room is ELITE) or
        its act `HARD_ACT` (4: every fight there, an event's included). Needs ``combat_hard`` (the room codes)."""
        if self._hard_rooms is None:
            raise RuntimeError("hard_rows needs combat_hard (the hard class's rooms)")
        return np.isin(scalars[:, self.col_room], self._hard_rooms) | (scalars[:, self.col_act] == HARD_ACT)

    def _partition(self, par: np.ndarray) -> list[slice]:
        """The combat children ``par`` (env-sorted) in `groups` contiguous sets by env (one set
        below `GROUP_MIN` children)."""
        if self.groups <= 1 or len(par) < GROUP_MIN:
            return [slice(0, len(par))]
        cuts = np.searchsorted(par, [self.n * i // self.groups for i in range(1, self.groups)])
        bounds = [0, *cuts.tolist(), len(par)]
        return [slice(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]

    def _lines_gen(self, ring, slot, roots, par, act, par_t, act_t, qfull, g: int, worlds: np.ndarray, write: bool = True,
                   turns: int | None = None, max_plies: int | None = None, det: np.ndarray | None = None):
        """One line set of the combat roots: wave 1 (every root action ``(par, act)`` on each of
        its root's ``worlds``, root-action-major: line ``p * W + i`` is root action ``p`` on world
        ``worlds[i]``; ``roots [N, W_all]`` are the roots' pool slots by env and world) and, under
        the turn horizon, the lines to the boundary (`_to_boundary_gen`; ``turns`` and ``max_plies`` the set's own horizon
        and ply bound, None: the search's, module docs "The combat search by room"). Writes each root
        action's q, the mean of its lines' values over the worlds, into ``qfull`` (``write``; the
        lines' values sent to the device in one copy, the mean taken there as before). Returns a
        dict: the counts ``plies``, ``boundary``, ``forced``, ``left`` and ``errors``, ``q`` (the
        lines' values, numpy float32 ``[P * W]``), ``q_t`` (the same on the device) and ``w1``
        (the wave). A generator (`_interleave`), on line set ``g``. Under ``combat_v_net`` (module docs "The win-probability
        mode of the combat search"; ``det`` then the call's seeds ``[N, W_all]``, each line's world's for its rerolls) the
        lines' values are win probabilities, NaN where a line has none, and a root action's q the mean over its worlds
        that have one (NaN with none: `_improve_gen` fills it)."""
        W = len(worlds)
        pw = self.combat_v_net is not None
        if W == 1:
            par_l, act_l = par, act
        else:
            lo = np.repeat(np.arange(len(par)), W)
            par_l, act_l = par[lo], act[lo]
        parents = roots[par_l, np.tile(worlds, len(par))]
        # The errored children's fallback: their roots' values (`_root_values`).
        w1 = self._expand(parents, act_l, _take(self.h0, par_l), _take(self.paid, par_l), ("root", par_l), g=g,
                          parent_turn=ring["scalars"][slot][:, self.col_turn][par_l],
                          **self._exit_envs(par_l, ring["potions"][slot][par_l] if "potions" in ring else None),
                          **self._tax_root(ring, slot, par_l), **self._key_root(ring, slot, par_l))
        out = {"plies": 0, "boundary": 0, "forced": 0, "left": 0, "errors": int(w1["err"].sum()), "w1": w1}
        if self.horizon == "turn":
            yield
            out["plies"], out["boundary"], out["forced"], out["left"], q_line = yield from self._to_boundary_gen(
                ring, slot, par_l, act_l, w1, g, turns, max_plies,
                **({"root_ids": parents, "root_det": det[par_l, np.tile(worlds, len(par))]} if pw else {}))
        else:
            q_line = w1["q"]  # the ply horizon: wave 1's values (its one wait)
        (q_t,) = self._h2d(torch.float32, q_line)
        if write:
            qfull[par_t, act_t] = q_t if W == 1 else q_t.view(len(par), W).nanmean(1) if pw else q_t.view(len(par), W).mean(1)
        out["q"], out["q_t"] = q_line, q_t
        return out

    def _improve_gen(
        self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, exclude: np.ndarray | None = None,
        clear: bool = True,
    ):
        """The combat roots' search (`improve`; the whole search before stage 3): every env the
        mask lets search, except those in ``exclude`` (the out-of-combat roots, which `_macro`
        searches, and `improve`'s ``skip`` rows), with ``horizon``. Leaves ``(qfull, legal)`` in
        ``self._combat`` (None when nothing was expanded). A generator (`_interleave`) returning
        the scores; the turn horizon's lines go in `_partition`'s interleaved sets; ``clear`` False
        leaves the pool to the caller."""
        mask = ring["mask"][slot].copy()
        allowed = self.searched(ring, slot)
        skipped = int((~allowed).sum())
        if exclude is not None:
            allowed = allowed & ~exclude
        mask[~allowed] = 0
        self._combat = None
        self._refused = self._errored = None
        self.last_line_close = [] if self.line_diag else None
        self._take_stats = {}
        self._took = np.zeros(mask.shape, dtype=bool) if self.take_kills and self.horizon == "turn" else None
        self._turns_charged = 0
        self._exit_stats = {}
        self._charge_stats = {}
        self._bound_stats = {}  # (v_rows "turn_start": the lines that played on past their ply bound)
        self._closed_win = np.zeros(mask.shape, dtype=bool) if self.close_on_win and self.horizon == "turn" else None
        self._pw_stats, self._cv_distinct = {}, 0  # (the win-probability mode's counts of the call: ``combat_v/*``, ``reroll/*``)
        self.last_combat_k = None
        self.last_combat_roots = np.zeros(0, dtype=np.int64)
        par, act = np.nonzero(mask)
        k = len(par)
        if k == 0:
            self.last = {"children": 0, "skipped_kinds": float(skipped)}
            return ml
        K, M = self.combat_k, self.combat_k_max
        # The combat search by room (module docs "The combat search by room"): the hard roots (an ELITE or a BOSS room, or Act
        # 4, read from each root's own row) get the hard class's K, turns and ply bound in a line set of their own; None, the
        # one class of before.
        hard = self.combat_hard
        hard_env = None if hard is None else self.hard_rows(ring["scalars"][slot])
        chs = (self.combat_hard_staged
               if (hard is not None and self.horizon == "turn" and self.combat_v_net is not None) else None)
        hk_first = min(int(chs["k1"]), hard["k"]) if chs is not None else (hard["k"] if hard is not None else K)
        hk2 = (int(chs["k2"]) if chs is not None and int(chs.get("k2") or 0) > 0 else (hard["k"] if hard is not None else K))
        hturns2 = (int(chs["turns2"]) if chs is not None and int(chs.get("turns2") or 0) > 0 else (hard["turns"] if hard is not None else self.horizon_turns))
        # the worlds seeded per env: K, or M with the adaptive expansion; by class the most of either's
        W = max(K, M) if hard is None else max(K, M, hard["k"], hard["k_max"], hk2)
        # The determinization stream is drawn for every env whatever the mask, so a run with the
        # mask off and one whose mask admits every row see the same seeds; world 0's seeds are the
        # one draw of before, world w's derive from them by a fixed stride (`WORLD_STRIDE`; the
        # determinizer hashes its seed), so the stream advances by N whatever K or M: K 1 draws as
        # before, and the first K worlds are the same whatever M, at every call (module docs).
        det = self.rng.integers(0, 1 << 63, self.n, dtype=np.uint64)[:, None]
        if W > 1:
            det = (det + np.arange(W, dtype=np.uint64)[None, :] * np.uint64(WORLD_STRIDE)) & np.uint64((1 << 63) - 1)
        envs = np.flatnonzero(allowed) if skipped or exclude is not None else np.arange(self.n)
        roots = np.zeros((self.n, W), dtype=np.uint32)
        if hard_env is None:
            ids, failed_idx = self.env.pool_roots(np.repeat(envs, K), det[envs, :K].reshape(-1), strict=False)
            roots[envs, :K] = ids.reshape(-1, K)
            # An env any of whose K roots was refused (all of them are: the refusal is the state's).
            failed = envs[np.unique(np.asarray(failed_idx, dtype=np.int64) // K)] if len(failed_idx) else failed_idx
        else:  # each env its class's K worlds (the first K_e of its row), env-major as `_macro_setup` lays its roots out
            k_env = np.where(hard_env[envs], hk_first, K)
            flat = det[envs][np.arange(W)[None, :] < k_env[:, None]]
            ids, failed_idx = self.env.pool_roots(np.repeat(envs, k_env), flat, strict=False)
            owner = np.repeat(np.arange(len(envs)), k_env)
            roots[envs[owner], np.arange(len(ids)) - np.repeat(np.cumsum(k_env) - k_env, k_env)] = ids
            failed = envs[np.unique(owner[np.asarray(failed_idx, dtype=np.int64)])] if len(failed_idx) else failed_idx
        if self._async is not None:  # the combat roots' slots: released at the call's end (module docs "The asynchronous macro search")
            self._combat_slots.append(ids)
        if len(failed) and self.refused_surrogate:  # its row keeps the PPO surrogate (`ppo.searched_rows`)
            self.last_unsearched[failed] = True
        if len(failed):  # a root that cannot be determinized (Runic Dome; a run's Acts 2-3): its env acts by the policy alone
            self._refused = np.asarray(failed, dtype=np.int64)  # and has no improved root value (`_root_value`)
            keep = ~np.isin(par, failed)
            par, act = par[keep], act[keep]
            k = len(par)
            if k == 0:
                if clear:
                    self._pool_clear()
                self.last = {"children": 0, "undeterminized": float(len(failed)), "skipped_kinds": float(skipped)}
                return ml
        self.last_combat_roots = np.unique(par)  # the combat roots expanded this call (the expert's eligible roots)
        par_t, act_t = self._h2d(torch.long, par, act)
        qfull = torch.zeros_like(ml)
        legal = self._to_dev(mask) != 0  # the searched envs' legal actions
        grand = second = 0
        self.last_second_ply = None
        first = np.arange(K)
        times: list[float] = []
        reg = hrd = None  # the combat search by room: the regular and the hard root actions (index arrays into par)
        if self.horizon == "turn" and hard_env is not None:
            # The combat search by room (module docs): the regular root actions in `_partition`'s sets as before (the hard ones
            # taken out), the hard ones in one more set with their own worlds, turns and ply bound, on its own block.
            hp = hard_env[par]
            reg, hrd = np.flatnonzero(~hp), np.flatnonzero(hp)
            (reg_t,), (hrd_t,) = self._h2d(torch.long, reg), self._h2d(torch.long, hrd)  # (two lengths: two copies)
            sets = []
            if len(reg):
                pr, ar, prt, art = par[reg], act[reg], par_t[reg_t], act_t[reg_t]
                sets = [self._lines_gen(ring, slot, roots, pr[p], ar[p], prt[p], art[p], qfull, g, first, det=det)
                        for g, p in enumerate(self._partition(pr))]
            n_reg_sets = len(sets)
            if len(hrd):
                sets.append(self._lines_gen(ring, slot, roots, par[hrd], act[hrd], par_t[hrd_t], act_t[hrd_t], qfull, self.g_hard,
                                            np.arange(hk_first), turns=hard["turns"], max_plies=hard["plies"], det=det))
            times = [0.0] * len(sets)
            outs = yield from _interleave(sets, times, [0.0] * len(sets))
        elif self.horizon == "turn":
            sets = [
                self._lines_gen(ring, slot, roots, par[p], act[p], par_t[p], act_t[p], qfull, g, first, det=det)
                for g, p in enumerate(self._partition(par))
            ]
            outs = yield from _interleave(sets)
        else:
            outs = [(yield from self._lines_gen(ring, slot, roots, par, act, par_t, act_t, qfull, 0, first))]
        counts = {key: sum(o[key] for o in outs) for key in ("plies", "boundary", "forced", "left", "errors")}
        w1 = outs[0]["w1"]
        if reg is None:
            lines = k * K
            # The root actions all of whose wave-1 children errored (each such child's q is the root's own value: no searched
            # q; the improved root value leaves them out, `_root_value`). Host bookkeeping only; the lines are root-action-major.
            err_lines = (np.concatenate([o["w1"]["err"] for o in outs]) if len(outs) > 1 else outs[0]["w1"]["err"]).reshape(k, K).astype(bool)
            err_opt = err_lines.all(1)
        else:  # by class: [k, W] with False past a root action's own worlds (the expansion's form), the all-errored test per class
            lines = len(reg) * K + len(hrd) * hk_first
            err_lines = np.zeros((k, W), dtype=bool)
            err_opt = np.zeros(k, dtype=bool)
            if len(reg):
                e = np.concatenate([o["w1"]["err"] for o in outs[:n_reg_sets]]).reshape(len(reg), K).astype(bool)
                err_lines[reg, :K], err_opt[reg] = e, e.all(1)
            if len(hrd):
                e = outs[-1]["w1"]["err"].reshape(len(hrd), hk_first).astype(bool)
                err_lines[hrd, :hk_first], err_opt[hrd] = e, e.all(1)
        # The free-kill penalty at the roots (module docs): -P in the expanded root actions' q,
        # applied after the lines (below); the adaptive rule judges the actions with it.
        pen = None
        if self.col_fk is not None:
            fk = ring["scalars"][slot][par, self.col_fk:self.col_fk + len(FREE_KILL_COLUMNS)].astype(np.int64)
            pen = free_kill_misses(fk, act.astype(np.int64))
        kstats: dict[str, float] = {}
        cls2: dict[str, tuple] = {}  # the combat search by room: per class its expansion's second set (out, seconds, lines, roots)
        if reg is not None and W > 1:
            # The combat search by room: the lines' values per class into one [k, W] table (NaN past a root action's own worlds, the
            # expansion's form, so `combat_k_stats` and the rollout trace read it as they read an expanded call's), then each
            # class's variance-adaptive expansion (module docs: the regular class's combat_k_max and combat_k_c, the hard class's
            # k_max and c) as a second line set of its own on worlds K_c to M_c - 1 with the class's turns and bound, the two
            # second sets interleaved; a root action's q is then the mean over all its worlds.
            q_np = np.full((k, W), np.nan)
            classes = {}  # name -> (root actions, on the device, K, M, c, turns, plies, the first set's values [n, K] on the device, block)
            if len(reg):
                q_reg_t = torch.cat([o["q_t"] for o in outs[:n_reg_sets]]) if n_reg_sets > 1 else outs[0]["q_t"]
                q_np[reg, :K] = np.concatenate([o["q"] for o in outs[:n_reg_sets]]).reshape(len(reg), K)
                classes["combat_regular"] = (reg, reg_t, K, M, self.combat_k_c, None, None, q_reg_t.view(len(reg), K), 0)
            if len(hrd):
                q_np[hrd, :hk_first] = outs[-1]["q"].reshape(len(hrd), hk_first)
                classes["combat_hard"] = (hrd, hrd_t, hk_first, hard["k_max"], hard["c"], hard["turns"], hard["plies"],
                                          outs[-1]["q_t"].view(len(hrd), hk_first), self.g_hard)
            offset = None if pen is None else -self.fk_penalty * pen
            n_w = np.where(hard_env[par], hk_first, K).astype(np.int64)
            # Paired-world successive-elimination Stage 2 for `combat_hard` under `combat_v_net`:
            # eliminates actions clearly dominated by the Stage-1 leader on the first `hk_first` paired worlds,
            # then confirms only the surviving contenders on worlds `hk_first..hk2-1` (or `0..hk2-1` when `hturns2 != hard["turns"]`).
            if chs is not None and len(hrd) > 0 and (hk2 > hk_first or hturns2 != hard["turns"]):
                lg_all = self._root_logits(ml)[par[hrd], act[hrd]].astype(np.float64) if self.beta > 0 else np.zeros(len(hrd))
                q1_hrd = q_np[hrd, :hk_first].astype(np.float64)
                s1_hrd = q1_hrd + (lg_all[:, None] / float(self.beta) if self.beta > 0 else 0.0)
                c_thr, margin, se_floor = float(chs["c"]), float(chs["margin"]), float(chs["se_floor"])
                keep_hrd = np.zeros(len(hrd), dtype=bool)
                staged_env_set: set[int] = set()
                hrd_envs = np.unique(par[hrd])
                for env_i in hrd_envs:
                    loc_e = np.flatnonzero(par[hrd] == env_i)
                    if len(loc_e) <= 1:
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        s_mean = np.nanmean(s1_hrd[loc_e], axis=1)
                    s_rank = np.where(np.isfinite(s_mean), s_mean, -np.inf)
                    best_loc = int(loc_e[int(np.argmax(s_rank))])
                    chal = []
                    for li in loc_e:
                        li = int(li)
                        if li == best_loc:
                            continue
                        d = s1_hrd[best_loc] - s1_hrd[li]
                        ok = np.isfinite(d)
                        n_ok = int(ok.sum())
                        if n_ok < 2:
                            chal.append(li)
                            continue
                        d_bar = float(d[ok].mean())
                        se = max(float(d[ok].std(ddof=1)) / math.sqrt(n_ok), se_floor)
                        if d_bar <= c_thr * se or d_bar <= margin:
                            chal.append(li)
                    if chal:
                        keep_hrd[best_loc] = True
                        keep_hrd[chal] = True
                        staged_env_set.add(int(env_i))
                kstats["combat_hard_staged/roots"] = float(len(hrd_envs))
                kstats["combat_hard_staged/stage2_roots"] = float(len(staged_env_set))
                kstats["combat_hard_staged/early_exit_roots"] = float(len(hrd_envs) - len(staged_env_set))
                kstats["combat_hard_staged/total_actions"] = float(len(hrd))
                kstats["combat_hard_staged/kept_actions"] = float(keep_hrd.sum())
                if keep_hrd.any():
                    sel_envs = np.asarray(sorted(staged_env_set), dtype=np.int64)
                    if hk2 > hk_first:
                        ids2, failed2 = self.env.pool_roots(
                            np.repeat(sel_envs, hk2 - hk_first), det[sel_envs, hk_first:hk2].reshape(-1), strict=False
                        )
                        if self._async is not None:
                            self._combat_slots.append(ids2)
                        roots[sel_envs, hk_first:hk2] = ids2.reshape(-1, hk2 - hk_first)
                        if len(failed2):
                            bad_e = sel_envs[np.unique(np.asarray(failed2, dtype=np.int64) // (hk2 - hk_first))]
                            keep_hrd &= ~np.isin(par[hrd], bad_e)
                            for be in bad_e:
                                staged_env_set.discard(int(be))
                    if keep_hrd.any():
                        loc = np.flatnonzero(keep_hrd)
                        sel = hrd[loc]
                        sel_t, loc_t = self._h2d(torch.long, sel, loc)
                        same_turns = hturns2 == hard["turns"]
                        w2_worlds = np.arange(hk_first, hk2) if same_turns else np.arange(0, hk2)
                        t_s2 = time.perf_counter()
                        out2 = yield from self._lines_gen(
                            ring, slot, roots, par[sel], act[sel], par_t[sel_t], act_t[sel_t], qfull, self.g_hard,
                            w2_worlds, write=False, turns=hturns2, max_plies=hard["plies"], det=det
                        )
                        secs2 = time.perf_counter() - t_s2
                        for key in counts:
                            counts[key] += out2[key]
                        lines_s2 = len(sel) * len(w2_worlds)
                        lines += lines_s2
                        q2_t = out2["q_t"].view(len(sel), len(w2_worlds))
                        err2 = out2["w1"]["err"].reshape(len(sel), len(w2_worlds)).astype(bool)
                        if same_turns:
                            q1_t = outs[-1]["q_t"].view(len(hrd), hk_first)
                            q_comb = torch.cat([q1_t[loc_t], q2_t], 1).nanmean(1)
                            qfull[par_t[sel_t], act_t[sel_t]] = q_comb
                            q_np[sel, hk_first:hk2] = out2["q"].reshape(len(sel), len(w2_worlds))
                            err_lines[sel, hk_first:hk2] = err2
                            err_opt[sel] &= err2.all(1)
                        else:
                            qfull[par_t[sel_t], act_t[sel_t]] = q2_t.nanmean(1)
                            q_np[sel, :hk2] = out2["q"].reshape(len(sel), len(w2_worlds))
                            err_lines[sel, :hk2] = err2
                            err_opt[sel] = err2.all(1)
                        n_w[sel] = hk2
                        cls2["combat_hard"] = (out2, secs2, lines_s2, len(staged_env_set))
                        # Ensure actions eliminated in Stage 1 on a staged root cannot overtake Stage-2 confirmed contenders.
                        pruned_loc = np.flatnonzero(~keep_hrd & np.isin(par[hrd], list(staged_env_set)))
                        if len(pruned_loc):
                            pruned_sel = hrd[pruned_loc]
                            (ps_t,) = self._h2d(torch.long, pruned_sel)
                            qfull[par_t[ps_t], act_t[ps_t]] = -1.0
                kstats["combat_hard_staged/lines_saved"] = float(len(hrd) * hard["k"] - (len(hrd) * hk_first + (cls2["combat_hard"][2] if "combat_hard" in cls2 else 0)))
            expanded = np.zeros(k, dtype=bool)
            lg = None
            sets2, meta2 = [], []
            for name, (idx, idx_t, Kc, Mc, cc, turns_c, plies_c, q_c_t, g2) in classes.items():
                if Mc <= Kc:
                    continue
                # Every rule's verdict on the class's K_c worlds (``expand_se``; the "score" pair by q_bar + l / beta): the chosen one
                # expands, all three are counted per class (the would-fire diagnostics).
                if lg is None and self.beta > 0:
                    lg = self._root_logits(ml)[par, act].astype(np.float64)
                fire = combat_k_fire(q_np[idx, :Kc], par[idx], cc, None if offset is None else offset[idx], logit=None if lg is None else lg[idx],
                                     beta=self.beta, se=self.expand_se)
                for r, f in fire.items():
                    kstats[f"{name}/expand_would_fire/{r}"] = float(len(np.unique(par[idx][f])))
                exp_c = fire[self.expand_rule].copy()
                if exp_c.any():
                    sel_envs = np.unique(par[idx][exp_c])
                    ids2, failed2 = self.env.pool_roots(np.repeat(sel_envs, Mc - Kc), det[sel_envs, Kc:Mc].reshape(-1), strict=False)
                    if self._async is not None:
                        self._combat_slots.append(ids2)
                    roots[sel_envs, Kc:Mc] = ids2.reshape(-1, Mc - Kc)
                    if len(failed2):  # a root determinized once is determinized again; a guard all the same
                        exp_c &= ~np.isin(par[idx], sel_envs[np.unique(np.asarray(failed2, dtype=np.int64) // (Mc - Kc))])
                if exp_c.any():
                    sel, loc = idx[exp_c], np.flatnonzero(exp_c)
                    sel_t, loc_t = self._h2d(torch.long, sel, loc)
                    sets2.append(self._lines_gen(ring, slot, roots, par[sel], act[sel], par_t[sel_t], act_t[sel_t], qfull, g2, np.arange(Kc, Mc),
                                                 write=False, turns=turns_c, max_plies=plies_c))
                    meta2.append((name, sel, sel_t, loc_t, Kc, Mc, q_c_t))
                    expanded[sel] = True
            if sets2:
                times2 = [0.0] * len(sets2)
                outs2 = yield from _interleave(sets2, times2, [0.0] * len(sets2))
                for (name, sel, sel_t, loc_t, Kc, Mc, q_c_t), out2, secs in zip(meta2, outs2, times2):
                    for key in counts:
                        counts[key] += out2[key]
                    lines += len(sel) * (Mc - Kc)
                    q2 = out2["q_t"].view(len(sel), Mc - Kc)
                    err2 = out2["w1"]["err"].reshape(len(sel), Mc - Kc).astype(bool)
                    err_opt[sel] &= err2.all(1)
                    qfull[par_t[sel_t], act_t[sel_t]] = torch.cat([q_c_t[loc_t], q2], 1).mean(1)
                    q_np[sel, Kc:Mc] = out2["q"].reshape(len(sel), Mc - Kc)
                    err_lines[sel, Kc:Mc] = err2
                    n_w[sel] = Mc
                    cls2[name] = (out2, secs, len(sel) * (Mc - Kc), len(np.unique(par[sel])))
            self.last_combat_k = {"par": par, "act": act, "q": q_np, "worlds": n_w, "expanded": expanded, "err": err_lines}
            if (n_w >= 2).all():  # (the world diagnostics need two worlds at every root action: a 1-world class leaves them out)
                kstats.update(combat_k_stats(q_np, par, offset))
            kstats["combat_k/expanded_roots"] = float(len(np.unique(par[expanded])))
            kstats["combat_k/lines"] = float(lines)
        elif K > 1:  # K worlds at combat roots (module docs): the lines' values (on the host already: C2), for the rule and the diagnostics
            q_lines = torch.cat([o["q_t"] for o in outs]) if len(outs) > 1 else outs[0]["q_t"]
            q_np = (np.concatenate([o["q"] for o in outs]) if len(outs) > 1 else outs[0]["q"]).reshape(k, K).astype(np.float64)
            offset = None if pen is None else -self.fk_penalty * pen
            n_w = np.full(k, K, dtype=np.int64)
            expanded = np.zeros(k, dtype=bool)
            would: dict[str, float] = {}
            if M > K:  # the variance-adaptive expansion: M - K more worlds for the roots the rule selects
                # Every rule's verdict on the K worlds (``expand_se``; the "score" pair by q_bar + l / beta, l the masked
                # logit the score below adds): the chosen one expands, all three are counted (the would-fire diagnostics).
                lg = self._root_logits(ml)[par, act].astype(np.float64) if self.beta > 0 else None
                fire = combat_k_fire(q_np, par, self.combat_k_c, offset, logit=lg, beta=self.beta, se=self.expand_se)
                would = {r: float(len(np.unique(par[f]))) for r, f in fire.items()}
                expanded = fire[self.expand_rule].copy()
                if expanded.any():
                    sel_envs = np.unique(par[expanded])
                    ids2, failed2 = self.env.pool_roots(np.repeat(sel_envs, M - K), det[sel_envs, K:M].reshape(-1), strict=False)
                    if self._async is not None:
                        self._combat_slots.append(ids2)
                    roots[sel_envs, K:M] = ids2.reshape(-1, M - K)
                    if len(failed2):  # a root determinized once is determinized again; a guard all the same
                        expanded &= ~np.isin(par, sel_envs[np.unique(np.asarray(failed2, dtype=np.int64) // (M - K))])
                if expanded.any():
                    sel = np.flatnonzero(expanded)
                    (sel_t,) = self._h2d(torch.long, sel)
                    out2 = yield from self._lines_gen(ring, slot, roots, par[sel], act[sel], par_t[sel_t], act_t[sel_t], qfull, 0,
                                                      np.arange(K, M), write=False)
                    for key in counts:
                        counts[key] += out2[key]
                    lines += len(sel) * (M - K)
                    q2 = out2["q_t"].view(len(sel), M - K)
                    err2 = out2["w1"]["err"].reshape(len(sel), M - K).astype(bool)
                    err_opt[sel] &= err2.all(1)
                    qfull[par_t[sel_t], act_t[sel_t]] = torch.cat([q_lines.view(k, K)[sel_t], q2], 1).mean(1)
                    q_np = np.concatenate([q_np, np.full((k, M - K), np.nan)], 1)
                    q_np[sel, K:] = out2["q"].reshape(len(sel), M - K)
                    err_lines = np.concatenate([err_lines, np.zeros((k, M - K), dtype=bool)], 1)
                    err_lines[sel, K:] = err2
                    n_w[sel] = M
            # (``err``: per pair and world whether the line's root step errored, its q the root's value: the rollout trace)
            self.last_combat_k = {"par": par, "act": act, "q": q_np, "worlds": n_w, "expanded": expanded, "err": err_lines}
            kstats = combat_k_stats(q_np, par, offset)
            kstats["combat_k/expanded_roots"] = float(len(np.unique(par[expanded])))
            kstats["combat_k/lines"] = float(lines)
            for r, n_fire in would.items():  # with the expansion on: the roots each rule would have expanded
                kstats[f"combat_k/expand_would_fire/{r}"] = n_fire
        plies, boundary, forced, left_combat, errors = (counts[key] for key in ("plies", "boundary", "forced", "left", "errors"))
        if self.horizon != "turn" and self.depth >= 2 and self.top_m > 0:
            # The top-m root actions by the Gumbel-perturbed score, among those whose child goes
            # on (a child that ended has its exact q; an errored one says nothing; one that left
            # the combat is valued where it stands: module docs).
            score1 = torch.where(legal, ml + self.beta * qfull, ml)
            u = torch.rand_like(score1).clamp_(1e-9, 1.0 - 1e-9)
            key = torch.where(legal, score1 - torch.log(-torch.log(u)), torch.full_like(score1, -1e9))
            m = min(self.top_m, key.shape[-1])
            _, top = key.topk(m, dim=-1)  # [N, m]
            index = torch.full((self.n, key.shape[-1]), -1, dtype=torch.long, device=self.device)
            index[par_t, act_t] = torch.arange(k, device=self.device)
            c = index.gather(1, top).flatten()  # the wave-1 child of each (root, top action), -1 if none
            okc = c >= 0
            c = c[okc]
            left = self._left_combat(w1["turn"], ring["scalars"][slot][:, self.col_turn][par]) & ~(w1["done"] | w1["err"])
            left_combat = int(left.sum())
            goes_on = ~self._to_dev(w1["done"] | w1["err"] | left)
            c = c[goes_on[c]]
            if c.numel():
                cmask = w1["mask"][c]  # [S, 256]
                expand = cmask
                if self.top_m2 > 0:  # up to top_m2 legal actions per child, Gumbel-top-k of its logits
                    cml0 = masked_logits(w1["logits"][c], cmask)
                    u2 = torch.rand_like(cml0).clamp_(1e-9, 1.0 - 1e-9)
                    key2 = torch.where(cmask, cml0 - torch.log(-torch.log(u2)), torch.full_like(cml0, -1e9))
                    top2 = key2.topk(min(self.top_m2, key2.shape[-1]), dim=-1).indices
                    expand = torch.zeros_like(cmask).scatter_(1, top2, True) & cmask
                si, b = expand.nonzero(as_tuple=True)
                second = c.numel()
                self.last_second_ply = (c, expand)
                if si.numel():
                    c_np, si_np, b_np = c.cpu().numpy(), si.cpu().numpy(), b.cpu().numpy()
                    w2 = self._expand(
                        w1["ids"][c_np][si_np], b_np, w1["h0"][c_np][si_np], w1["paid"][c_np][si_np], w1["v"][c_np][si_np],
                        wave=("combat2", 0), parent_turn=w1["turn"][c_np][si_np],
                        **self._exit_envs(par[c_np][si_np], (w1, c_np[si_np])),
                        **self._chg_kw(w1, c_np[si_np]), **self._tax_kw(w1, c_np[si_np]), **self._key_kw(w1, c_np[si_np]),
                    )
                    grand = len(si_np)
                    # Completed Q-values: the child's value head where an action was not expanded
                    # (the waves' values on the device: `_dev`).
                    v1 = self._dev(w1, "v")
                    q2 = v1[c][:, None].expand(cmask.shape).clone()
                    q2[si, b] = self._dev(w2, "q")
                    cml = masked_logits(w1["logits"][c], cmask)
                    p2 = torch.softmax(torch.where(cmask, cml + self.beta * q2, cml), -1)
                    vprime = (p2 * torch.where(cmask, q2, torch.zeros_like(q2))).sum(-1)
                    qfull[par_t[c], act_t[c]] = self._dev(w1, "r")[c] + self.gamma * vprime
        penalized = 0
        if pen is not None:  # the free-kill penalty at the roots (module docs): -P in the expanded root actions' q (once per action)
            penalized = int(pen.sum())
            if penalized:
                (pen_t,) = self._h2d(torch.float32, pen)
                qfull[par_t, act_t] -= self.fk_penalty * pen_t
        if self.combat_v_net is not None:
            # The win-probability mode (module docs "The win-probability mode of the combat search"): a root action none of
            # whose worlds has a value (every line errored, was cut or stayed open) takes the mean of its root's other
            # actions' q (no information: its score against them is its prior's), 0 at a root without one, and is left out
            # of the improved root value (``_errored``, which under the mode holds these actions).
            q_opt = qfull[par_t, act_t]
            none = q_opt.isnan()
            err_opt = none.cpu().numpy()
            if err_opt.any():
                ok = ~none
                tot = torch.zeros(self.n, dtype=q_opt.dtype, device=q_opt.device).index_add_(0, par_t[ok], q_opt[ok])
                cnt = torch.zeros(self.n, dtype=q_opt.dtype, device=q_opt.device).index_add_(0, par_t[ok], torch.ones_like(q_opt[ok]))
                qfull[par_t, act_t] = torch.where(none, (tot / cnt.clamp_min(1.0))[par_t], q_opt)
        if clear:
            self._pool_clear()
        self._sync("combat_diag")
        score = torch.where(legal, ml + self.beta * qfull, ml)
        # Diagnostics: the improvement in q under the target against the policy, how often the
        # argmax moved, the target's entropy.
        p_old = torch.softmax(ml, -1)
        p_new = torch.softmax(score, -1)
        q0 = torch.where(legal, qfull, torch.zeros_like(qfull))
        self.last = {
            "children": float(lines),  # the wave-1 children: one line per root action and world
            "q_gain": float(((p_new - p_old) * q0).sum(-1).mean()),
            "agreement": float((ml.argmax(-1) == score.argmax(-1)).float().mean()),
            "target_entropy": float(-(p_new * torch.log(p_new.clamp_min(1e-12))).masked_fill(~legal, 0.0).sum(-1).mean()),
            "errors": float(errors),
            "undeterminized": float(len(failed)),
            "grandchildren": float(grand),
            "second_ply_children": float(second),
            "plies": float(plies),
            "at_boundary": float(boundary),
            "forced_boundary": float(forced),
            "left_combat": float(left_combat),
            "skipped_kinds": float(skipped),
            **kstats,  # ``combat_k/``: K worlds at combat roots (K > 1 only)
        }
        if self.col_fk is not None:  # root actions given the free-kill penalty
            self.last["free_kill_penalized"] = float(penalized)
        if self.turn_cost > 0:  # line steps charged the combat turn cost (turns passed)
            self.last["turns_charged"] = float(self._turns_charged)
        if self.exit_snap is not None:  # the combat exit term: the leaves priced, without a snapshot, passed again
            self.last.update({k: self._exit_stats.get(k, 0.0) for k in ("exit/priced", "exit/no_snapshot", "exit/pass_rows")})
            if self.exit_w is not None:  # (the separate W in the combat exit term: the rows passed through it)
                self.last["exit/w_net_rows"] = self._exit_stats.get("exit/w_net_rows", 0.0)
        if self.charges is not None:  # the combat charges: the line steps charged and their sum, the fight ends paid and theirs
            self.last.update({k: self._charge_stats.get(k, 0.0)
                              for k in ("charges/line_steps", "charges/line_sum", "charges/ends", "charges/end_sum")})
        if self._closed_win is not None:  # lines closed where their combat was won into another combat
            self.last["closed_on_win"] = float(self._closed_win.sum())
        if getattr(self, "v_turn_start", False):  # V at the turn starts only: the lines that played on past their ply bound
            self.last.update({k: self._bound_stats.get(k, 0.0) for k in ("open_at_bound", "bound_plies", "open_past_bound")})
        if self.combat_v_net is not None:
            # The win-probability mode (module docs): the call's counts (``combat_v/*``, ``reroll/*``: the line sets' sums),
            # the rows V's passes ran (the distinct ones) and the root actions without a valued world.
            self.last.update({**self._pw_stats, "combat_v/run": float(self._cv_distinct), "combat_v/unvalued_options": float(err_opt.sum())})
        if self._took is not None:  # the lines that took a free kill, and the root targets' mass on them
            took = self._to_dev(self._took) & legal
            rows = took.any(-1)
            st = self._take_stats
            st["take/lines"] = float(self._took.sum())
            st["take/roots"] = float(rows.sum())
            st["take/mass_target_sum"] = float((p_new * took).sum(-1)[rows].sum())
            st["take/mass_policy_sum"] = float((p_old * took).sum(-1)[rows].sum())
            self.last.update({k: float(v) for k, v in st.items()})
        if reg is not None:
            # The combat search by room (module docs): per class (``combat_hard/``, ``combat_regular/``) its roots, root actions,
            # lines, plies, boundaries, forced ends, the seconds of its set's turns in the interleave (its pool calls, bookkeeping
            # and waits for its own leaves; the sets overlap, so the two do not add up to the wall time), and its gain and
            # agreement sums (`RATIOS`: ``q_gain`` and ``agreement`` over ``roots``).
            gain = ((p_new - p_old) * q0).sum(-1)
            agree = ml.argmax(-1) == score.argmax(-1)
            hard_t = self._to_dev(hard_env)
            rows = legal.any(-1)
            for name, idx, outs_c, secs in (("combat_hard", hrd, outs[n_reg_sets:], times[n_reg_sets:]),
                                            ("combat_regular", reg, outs[:n_reg_sets], times[:n_reg_sets])):
                on = rows & (hard_t if name == "combat_hard" else ~hard_t)
                out2, secs2, lines2, roots2 = cls2.get(name, (None, 0.0, 0, 0))  # the class's expansion's second set (module docs)
                outs_c = list(outs_c) + ([out2] if out2 is not None else [])
                self.last.update({
                    f"{name}/roots": float(on.sum()), f"{name}/root_actions": float(len(idx)),
                    f"{name}/lines": float(len(idx) * (hk_first if name == "combat_hard" else K) + lines2),
                    f"{name}/plies": float(sum(o["plies"] for o in outs_c)), f"{name}/at_boundary": float(sum(o["boundary"] for o in outs_c)),
                    f"{name}/forced_boundary": float(sum(o["forced"] for o in outs_c)), f"{name}/s": float(sum(secs) + secs2),
                    f"{name}/q_gain_sum": float(gain[on].sum()), f"{name}/agree_sum": float(agree[on].sum()),
                    f"{name}/expanded_roots": float(roots2), f"{name}/expanded_lines": float(lines2),
                    # (the win-probability mode alone: the class's lines that left their fight alive, valued by their rerolls)
                    **({f"{name}/left_combat": float(sum(o["left"] for o in outs_c))} if self.combat_v_net is not None else {}),
                })
        self._combat = (qfull, legal)
        if err_opt.any():
            self._errored = (par[err_opt], act[err_opt])
        return score


class Expert:
    """The expert search on a slice of roots (module docs "Expert iteration on a slice of roots"): a second `Lookahead`
    (``la``) built from ``base``'s settings with ``spec``'s overrides (`EXPERT_OVERRIDES`; ``spec["frac"]`` in (0, 1] is the
    fraction of the searched roots it takes), its streams seeded from the base's ``det_seed`` and `EXPERT_SALT`, sharing the
    base's `ExitSnapshots` and (through `Lookahead.reset` and `advance`) its reward state. `run` is called by
    `Lookahead.improve` after the regular search."""

    def __init__(self, base: "Lookahead", spec: dict):
        spec = dict(spec)
        frac = spec.pop("frac", None)
        if frac is None or not (math.isfinite(float(frac)) and 0.0 < float(frac) <= 1.0):
            raise ValueError(f"expert['frac'] (the fraction of the searched roots the expert takes) must lie in (0, 1], not {frac!r}")
        unknown = sorted(set(spec) - EXPERT_OVERRIDES)
        if unknown:
            raise ValueError(f"expert settings {unknown} are not among the overrides {sorted(EXPERT_OVERRIDES)}")
        det = int(base.settings["det_seed"])
        streams = np.random.SeedSequence([det, EXPERT_SALT]).spawn(2)
        # The expert's own `Lookahead`: one K per class (no K by kind, no adaptive expansion), the base's exit snapshots.
        settings = {**base.settings, "macro_k_kinds": None, "macro_k_max": 0, "combat_k_max": 0, **spec,
                    "det_seed": int(streams[0].generate_state(1, dtype=np.uint64)[0] >> np.uint64(1)),
                    "exit_snapshots": base.exit_snap, "charges": base.charges, "expert": None,
                    # (the waypoint log is the base search's alone: the expert's lines log nothing and hand the sink no row)
                    "macro_wp_log": False, "macro_wp_sink": None, "macro_wp_tables": None, "macro_wp_obs_base": 0}
        self.la = Lookahead(base.env, base.agent, base.tables, base.device, **settings)
        self.base, self.frac = base, float(frac)
        self.rng = np.random.default_rng(streams[1])  # the roots' draw: one uniform per env and call
        self.match_game = base.kind_names.index("MATCH_GAME") if "MATCH_GAME" in base.kind_names else -1
        self.la.h0, self.la.paid = base.h0, base.paid

    def eligible(self, ring: dict[str, np.ndarray], slot: int) -> tuple[np.ndarray, np.ndarray]:
        """The regular search's roots of its last call the expert may take: the combat roots it expanded and the
        out-of-combat roots it determinized but MATCH_GAME's (env indices, one array per class). The regular search
        roots no MATCH_GAME decision since 2026-10-20 (module docs "The decision-kind mask"): the filter is a second
        guard."""
        b = self.base
        combat = b.last_combat_roots if b.last_combat_roots is not None else np.zeros(0, dtype=np.int64)
        macro = b.last_macro["envs"] if b.last_macro is not None else np.zeros(0, dtype=np.int64)
        if len(macro) and self.match_game >= 0:
            macro = macro[ring["scalars"][slot][macro, b.col_kind] != self.match_game]
        return np.asarray(combat, dtype=np.int64), np.asarray(macro, dtype=np.int64)

    @torch.no_grad()
    def run(self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        """After the regular search's call (its ``score``): the expert's roots drawn (each eligible root with its env's
        uniform below ``frac``), the expert's `_improve_call` on them alone (a `skip` mask over the rest; nothing runs
        with no root), its rows replacing theirs in the returned score (a root it refused keeps the regular score) and,
        under the acting temperature (the base's, which the expert shares), its acting rows theirs in the base's
        ``last_act_score``, the ``expert/*`` diagnostics into the base's ``last`` and the rows replaced into its
        ``last_expert_rows``."""
        t0 = time.perf_counter()
        b, la, n = self.base, self.la, self.la.n
        combat, macro = self.eligible(ring, slot)
        pick = self.rng.random(n) < self.frac
        chosen = np.zeros(n, dtype=bool)
        chosen[combat] = True
        chosen[macro] = True
        chosen &= pick
        took = np.zeros(n, dtype=bool)
        stats = {"expert/chosen": float(chosen.sum()), "expert/combat_roots": 0.0, "expert/macro_roots": 0.0, "expert/refused": 0.0,
                 "expert/pool_slots": 0.0, "expert/pool_slots_max": 0.0}
        if chosen.any():
            la._pool_peak = 0
            la._elite_paid = 0  # the annealed elite bonus: the expert's own paying line steps (`expert/elite_bonus_rows`)
            la._tax_paid = 0  # the hallway potion tax: likewise (`expert/potion_tax_rows`)
            la._key_paid = la._boss_paid = 0  # the key and boss bonuses: likewise (`expert/key_bonus_rows`, `expert/boss_bonus_rows`)
            la._forfeit_closed = 0  # the key forfeit's closes: likewise (the expert's own, not logged)
            score_e = la._improve_call(ring, slot, ml, v_root, ~chosen)
            if la.elite_bonus:
                stats["expert/elite_bonus_rows"] = float(la._elite_paid)
            if la.potion_tax:
                stats["expert/potion_tax_rows"] = float(la._tax_paid)
            if la.key_bonus is not None:
                stats["expert/key_bonus_rows"] = float(la._key_paid)
            if la.boss_bonus is not None:
                stats["expert/boss_bonus_rows"] = float(la._boss_paid)
            took_c = la.last_combat_roots if la.last_combat_roots is not None else np.zeros(0, dtype=np.int64)
            took_m = la.last_macro["envs"] if la.last_macro is not None else np.zeros(0, dtype=np.int64)
            took[took_c] = True
            took[took_m] = True
            # The diagnostics (module docs): the argmaxes' agreement and the expert's gain over the regular target, in its q.
            q_e, legal_e = la.q_legal()
            p_reg, p_e = torch.softmax(score, -1), torch.softmax(score_e, -1)
            gain = ((p_e - p_reg) * torch.where(legal_e, q_e, torch.zeros_like(q_e))).sum(-1)
            agree = score.argmax(-1) == score_e.argmax(-1)
            for name, idx in (("combat", took_c), ("macro", took_m)):
                stats[f"expert/{name}_roots"] = float(len(idx))
                if len(idx):
                    idx_t = la._to_dev(np.asarray(idx, dtype=np.int64))
                    stats[f"expert/agree_{name}_sum"] = float(agree[idx_t].sum())
                    stats[f"expert/q_gain_{name}_sum"] = float(gain[idx_t].sum())
            stats["expert/refused"] = float(chosen.sum() - took.sum())
            stats["expert/pool_slots"] = stats["expert/pool_slots_max"] = float(la._pool_peak)
            if took.any():  # the expert's rows (out of place: `score` may be `ml` itself)
                took_t = la._to_dev(took)
                score = torch.where(took_t[:, None], score_e, score)
                if b._act_split:  # the acting temperature (module docs): the expert's acting rows replace theirs as its targets do
                    b.last_act_score = torch.where(took_t[:, None], la.last_act_score, b.last_act_score)
                # The expert's rows' root value is the expert's own (module docs "The improved root value": the critic target
                # at an expert row is the expert's improved value, as its target is the expert's).
                if la.last_root_value is not None and b.last_root_value is not None:
                    b.last_root_value = torch.where(took_t, la.last_root_value, b.last_root_value)
            stats.update({f"expert/{k}": v for k, v in la.last.items()
                          if k not in ("q_gain", "agreement", "target_entropy", "act_agreement")})
        b.last_expert_rows = took
        stats["expert/s"] = time.perf_counter() - t0
        # The sums alone: the ratios (`RATIOS`' ``expert/agreement_*``, ``q_gain_*``) are the consumer's `finish_stats` over a
        # rollout's calls (``ppo.py``, `search_policy`), as the combat search's own ratios are; so a call's ``last`` at the
        # combat-only path (no `finish_stats` of its own) carries the same keys at f 0 and f > 0 but the expert's.
        b.last.update(stats)
        return score


class Staged:
    """The staged macro search (module docs "The staged macro search"): ``base`` is **stage 1** (the search its own
    settings give, run by `Lookahead.improve` as every call); this holds the later stages' `Lookahead`s on the same env
    (``screen``, None with the screen off, and ``confirm``, the last stage: ``base``'s settings with the stage's K, floors
    ahead and beta from ``spec``, `parse_staged`'s dict, the +M close in the place of ``base``'s close rule, a ceiling of
    at least `AHEAD_CEILING`, one K, every world of every option, no log), the three streams (`__init__`), and the last
    call's record (``last``). `run` is called by `Lookahead.improve` after the regular call."""

    def __init__(self, base: "Lookahead", spec: dict):
        self.base, self.spec = base, dict(spec)
        det = int(base.settings["det_seed"])
        streams = np.random.SeedSequence([det, STAGED_SALT]).spawn(2)
        # The streams (module docs): the last stage draws its worlds as a plain search of ``det_seed`` draws them (its own
        # `Lookahead` is built with ``det_seed``: the macro stream of that seed, N x its K a call), so stage 1 and the
        # screen take streams of their own, seeded from ``det_seed`` and `STAGED_SALT`: no stage's worlds are another's.
        # The combat roots' stream (``base.rng``) is untouched.
        base.macro_rng = np.random.default_rng(streams[0])
        common = {**base.settings, "macro_staged": None, "expert": None, "macro_k_kinds": None, "macro_k_max": 0,
                  # (the win-probability mode of the combat search is stage 1's alone: the later stages root no combat row)
                  "combat_v_net": None, "combat_w_net": None, "combat_rerolls": None,
                  # (the +M close alone: the base's own close rule, its one world and its world check are stage 1's)
                  "macro_one_room": False, "macro_waypoint": False, "macro_fork": False, "macro_one_world": False,
                  "macro_world_check": False,
                  # (`eval.search_kw_of`'s rule under the floors ahead close: the larger of the search's own and 1,000)
                  "macro_ceiling": max(int(base.settings["macro_ceiling"]), AHEAD_CEILING),
                  "exit_snapshots": base.exit_snap, "charges": base.charges,
                  # (the waypoint log is stage 1's alone, as the expert's)
                  "macro_wp_log": False, "macro_wp_sink": None, "macro_wp_tables": None, "macro_wp_obs_base": 0}

        def stage(name: str, seed: int) -> "Lookahead":
            return Lookahead(base.env, base.agent, base.tables, base.device,
                             **{**common, "macro_k": spec[f"{name}_k"], "macro_ahead": spec[f"{name}_ahead"],
                                "macro_beta": spec[f"{name}_beta"], "det_seed": seed})

        self.screen = (stage("screen", int(streams[1].generate_state(1, dtype=np.uint64)[0] >> np.uint64(1)))
                       if spec["screen"] == "on" else None)
        self.confirm = stage("confirm", det)
        for _, la in self.stages():
            la.h0, la.paid = base.h0, base.paid
        self.send_codes = np.asarray([base.kind_names.index(k) for k in spec["send_kinds"].split(",") if k in base.kind_names],
                                     dtype=np.int64)
        # The last call's record (module docs: per macro root of stage 1, numpy; None when the call had none).
        self.last: dict | None = None

    def stages(self) -> list[tuple[str, "Lookahead"]]:
        """The later stages' ``(name, Lookahead)``, in their order: the screen (unless off), the confirmation."""
        return ([("screen", self.screen)] if self.screen is not None else []) + [("confirm", self.confirm)]

    def _stage(self, la: "Lookahead", ring, slot: int, ml: torch.Tensor, v_root: torch.Tensor, roots: np.ndarray,
               options: np.ndarray | None) -> dict:
        """One later stage on the roots ``roots`` (env indices) under the option mask ``options`` (None: every legal option):
        its `Lookahead._improve_call` with every other row skipped (so no combat root, and the stage's draw of N x K as at
        every call). Returns the stage's numbers at the roots it searched (``envs``, ascending: ``roots`` but those its
        determinizer refused): ``options`` (the options expanded), ``q``, ``score`` (the call's rows: ``l / T + beta * q``
        at the options) and ``valued`` (the options with a searched q), host arrays ``[r, 256]``; ``rows_t``, the acting
        rows on the device (the scores at the options, ``NEG`` elsewhere); ``envs_t``; and ``lines``, ``plies``,
        ``stats`` (its ``macro/*`` diagnostics), ``s`` and ``pool`` (its pool slots' peak)."""
        t0 = time.perf_counter()
        skip = np.ones(la.n, dtype=bool)
        skip[roots] = False
        la._pool_peak = 0
        la._reset_paid()
        score = la._improve_call(ring, slot, ml, v_root, skip, options=options)
        out = {"envs": np.zeros(0, dtype=np.int64), "lines": 0.0, "plies": 0.0, "stats": {}, "pool": float(la._pool_peak)}
        lm = la.last_macro
        if lm is not None and len(lm["envs"]):
            envs = np.asarray(lm["envs"], dtype=np.int64)
            envs_t = la._to_dev(envs)
            q, expand = la.q_legal()
            expand_t, score_t = expand[envs_t], score[envs_t]
            host = torch.stack([q[envs_t], score_t]).cpu().numpy()
            out.update(envs=envs, envs_t=envs_t, options=expand_t.cpu().numpy(), q=host[0], score=host[1],
                       valued=la._macro_valued.cpu().numpy(),
                       rows_t=torch.where(expand_t, score_t, torch.full_like(score_t, NEG)),
                       lines=la.last["macro/lines"], plies=la.last["macro/plies"],
                       # (its sums and maxima: the ratios are `finish_stats`' over a play's calls, as the expert's)
                       stats={k: v for k, v in la.last.items() if k.startswith("macro/") and k.rpartition("/")[2] not in RATIOS})
        out["s"] = time.perf_counter() - t0
        return out

    @staticmethod
    def _burn(la: "Lookahead") -> None:
        """A stage's draw at a call it has no root at: `Lookahead._improve_call`'s own (N x K from its macro stream),
        dropped, so the stage's worlds at a call never depend on which calls before it had roots (a plain search draws
        at every call)."""
        la.macro_rng.integers(0, 1 << 63, (la.n, la.macro_k), dtype=np.uint64)

    @torch.no_grad()
    def run(self, ring: dict[str, np.ndarray], slot: int, ml: torch.Tensor, v_root: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        """After stage 1's call (``score`` its returned scores; the base's `q_legal` and ``last_macro`` its numbers): the
        send rule and the leaders from stage 1's q, the screen on the roots sent, the confirmation where a challenger
        leads (module docs "The staged macro search"), each a masked `Lookahead._improve_call` of its stage. Returns the
        acting scores ``[N, 256]`` (`Lookahead.last_act_score`): ``score`` with each of stage 1's roots' rows replaced, by
        ``ml``'s own row (the policy's argmax, greedy) unless the switch is confirmed at the root (the challenger's score
        above greedy's, strictly), then by the confirmation's scores at its two options, ``NEG`` elsewhere (its argmax:
        the challenger); with the screen off by the last stage's scores at every legal option wherever it ran (its
        argmax, the plain search's row). Writes
        ``last`` and the ``staged/*`` diagnostics into the base's ``last``; each later stage draws its seeds, at a call
        without a root of its too (`_burn`)."""
        t0 = time.perf_counter()
        b, sp = self.base, self.spec
        if getattr(b, "elite_bonus", 0.0) or getattr(b, "potion_tax", 0.0) or b.key_bonus is not None or b.boss_bonus is not None:
            raise RuntimeError("macro_staged is play time's: the trainer's annealed bonuses and taxes (set_elite_bonus, "
                               "set_potion_tax, set_key_bonus, set_boss_bonus) are not passed to its later stages")
        stats = {f"staged/{k}": 0.0 for k in STAGED_COUNTS}
        stats.update({"staged/screen_s": 0.0, "staged/confirm_s": 0.0, "staged/pool_slots_max": 0.0})
        self.last = None
        act = score
        ran = {name: False for name, _ in self.stages()}
        lm = b.last_macro
        if lm is not None and len(lm["envs"]):
            envs = np.asarray(lm["envs"], dtype=np.int64)  # stage 1's roots, ascending
            R, rr = len(envs), np.arange(len(envs))
            envs_t = b._to_dev(envs)
            q_all, legal_all = b.q_legal()
            ml_rows = ml[envs_t]
            prior_t = ml_rows if b.macro_prior_temp == 1.0 else ml_rows / b.macro_prior_temp  # (the score's prior, l / T)
            host = torch.stack([prior_t, q_all[envs_t], score[envs_t]]).cpu().numpy()  # (float32, as the search holds them)
            prior, q1, s1 = host[0], host[1], host[2]
            legal = legal_all[envs_t].cpu().numpy()
            g = ml_rows.argmax(-1).cpu().numpy().astype(np.int64)  # greedy: the prior's argmax (the first index at a tie)
            # The send rule (module docs): stage 1's gap, float64 arithmetic on its float32 q.
            other = legal.copy()
            other[rr, g] = False
            q64 = q1.astype(np.float64)
            gap = np.where(other, q64 - q64[rr, g][:, None], -np.inf).max(1)
            sc = ring["scalars"][slot][envs]
            kind, act_no = sc[:, b.col_kind].astype(np.int64), sc[:, b.col_act].astype(np.int64)
            by_gap = gap > sp["cut"]
            by_kind = np.isin(kind, self.send_codes) & (act_no >= 1) & (act_no <= sp["send_acts"])
            sent = {"rule": by_gap | by_kind, "all": np.ones(R, dtype=bool), "none": np.zeros(R, dtype=bool)}[sp["send"]]
            # The leaders (module docs): the non-greedy legal options by stage 1's score, highest first, ties by the action's
            # index (a stable sort of the row).
            L = sp["leaders"]
            order = np.argsort(-np.where(other, s1, -np.inf), axis=1, kind="stable")[:, :L]
            n_lead = np.minimum(other.sum(1), L)
            leaders = np.where(np.arange(order.shape[1])[None, :] < n_lead[:, None], order, -1).astype(np.int64)
            status = np.where(sent, STAY_NOLED, NOT_SENT).astype(np.int8)
            chal = np.full(R, -1, dtype=np.int64)
            led = np.zeros(R, dtype=bool)
            action = g.copy()
            rec_s = rec_c = None
            refused = 0
            go = sent  # the roots the last stage takes
            opt_c = None  # ... and its option mask (None: every legal option, the screen off)
            if self.screen is not None:
                go = np.zeros(R, dtype=bool)
                ask = sent & (n_lead > 0)  # (a root with no other legal option has nothing to screen)
                if ask.any():
                    opt = np.zeros(legal_all.shape, dtype=bool)
                    opt[envs[ask], g[ask]] = True
                    at, col = np.nonzero(leaders[ask] >= 0)
                    opt[envs[ask][at], leaders[ask][at, col]] = True
                    res = self._stage(self.screen, ring, slot, ml, v_root, envs[ask], opt)
                    ran["screen"] = True
                    pos = np.searchsorted(envs, res["envs"])  # the screened roots' places among stage 1's
                    lost = ask.copy()
                    lost[pos] = False
                    status[lost] = BAD  # (the screen's determinizer refused the root: none expected)
                    refused += int(lost.sum())
                    if len(pos):
                        ri = np.arange(len(pos))
                        lead = leaders[pos]
                        at_lead = np.maximum(lead, 0)
                        ok = (lead >= 0) & np.take_along_axis(res["valued"], at_lead, 1)  # the leaders with a searched q
                        ls = np.where(ok, np.take_along_axis(res["score"], at_lead, 1), -np.inf)
                        best = ls.argmax(1)  # the challenger: the best leader (the first of the leaders' order at a tie)
                        g_ok = res["valued"][ri, g[pos]]
                        has = g_ok & np.isfinite(ls[ri, best])
                        chal[pos] = np.where(has, lead[ri, best], -1)
                        led[pos] = has & (ls[ri, best] > res["score"][ri, g[pos]])
                        status[pos] = np.where(g_ok, STAY_NOLED, BAD)  # (greedy without a searched q there: none expected)
                        rec_s = {k: res[k] for k in ("envs", "options", "q", "score", "valued")}
                    stats.update({"staged/screen_roots": float(len(pos)), "staged/screen_lines": float(res["lines"]),
                                  "staged/screen_plies": float(res["plies"]), "staged/screen_s": res["s"],
                                  "staged/pool_slots_max": res["pool"]})
                    stats.update({f"staged/screen/{k}": v for k, v in res["stats"].items()})
                    go = led.copy()
                    if go.any():
                        opt_c = np.zeros(legal_all.shape, dtype=bool)
                        opt_c[envs[go], g[go]] = True
                        opt_c[envs[go], chal[go]] = True
            if go.any():
                res = self._stage(self.confirm, ring, slot, ml, v_root, envs[go], opt_c)
                ran["confirm"] = True
                pos = np.searchsorted(envs, res["envs"])
                lost = go.copy()
                lost[pos] = False
                status[lost] = BAD  # (the last stage's determinizer refused the root: none expected)
                refused += int(lost.sum())
                if len(pos):
                    if self.screen is not None:
                        # The confirmation's rule (the labeller's test): the challenger where its score is above greedy's,
                        # strictly; a tie stays with greedy whatever the two actions' order.
                        ri, gp, cp = np.arange(len(pos)), g[pos], chal[pos]
                        pick = np.where(res["score"][ri, cp] > res["score"][ri, gp], cp, gp)
                    else:
                        # The screen off: the argmax of the last stage's scores over every legal option (the first index at
                        # a tie): the plain search's own rule, which ``send=all`` replays.
                        pick = res["rows_t"].argmax(-1).cpu().numpy().astype(np.int64)
                    action[pos] = pick
                    status[pos] = np.where(pick != g[pos], CONFIRMED, STAY_LED)
                    rec_c = {k: res[k] for k in ("envs", "options", "q", "score", "valued")}
                stats.update({"staged/confirm_roots": float(len(pos)), "staged/confirm_lines": float(res["lines"]),
                              "staged/confirm_plies": float(res["plies"]), "staged/confirm_s": res["s"],
                              "staged/pool_slots_max": max(stats["staged/pool_slots_max"], res["pool"])})
                stats.update({f"staged/confirm/{k}": v for k, v in res["stats"].items()})
            # The acting rows (out of place: ``score`` may be ``ml`` itself): the policy's own at every root of stage 1; the
            # confirmation's where it confirmed the switch (its scores at the two options, the challenger's the larger); with
            # the screen off the last stage's wherever it ran (the plain search's rows).
            act = score.index_put((envs_t,), ml_rows)
            if rec_c is not None:
                rows = np.arange(len(pos)) if self.screen is None else np.flatnonzero(action[pos] != g[pos])
                if len(rows):
                    rows_t = b._to_dev(rows)
                    act = act.index_put((res["envs_t"][rows_t],), res["rows_t"][rows_t])
            stats["staged/roots"] = float(R)
            for code, name in enumerate(STAGED_STATUS):
                stats[f"staged/{name}"] = float((status == code).sum())
            stats.update({"staged/sent": float(sent.sum()), "staged/sent_gap": float((sent & by_gap).sum()),
                          "staged/sent_kind": float((sent & by_kind).sum()), "staged/refused": float(refused)})
            self.last = {"envs": envs, "kind": kind, "act": act_no, "g": g, "legal": legal, "prior": prior, "q": q1, "score": s1,
                         "gap": gap, "by_gap": by_gap, "by_kind": by_kind, "sent": sent, "leaders": leaders, "screen": rec_s,
                         "challenger": chal, "led": led, "confirm": rec_c, "status": status, "action": action}
        for name, la in self.stages():
            if not ran[name]:
                self._burn(la)
        stats["staged/s"] = time.perf_counter() - t0
        b.last.update(stats)
        return act

    @staticmethod
    def totals(acc: dict[str, float]) -> dict[str, int]:
        """The staged search's counts over a play, from the sums of its calls' diagnostics (`accumulate`'s ``acc`` at
        divisor 1: `search_policy`'s): `STAGED_COUNTS` (the macro roots stage 1 searched, each outcome's, the roots sent
        and by which reason, each later stage's roots, lines and line rows) and stage 1's own ``stage1_lines`` and
        ``stage1_plies`` (``macro/lines``, ``macro/plies``: the lines and rows it ran)."""
        out = {k: int(round(acc.get(f"staged/{k}", 0.0))) for k in STAGED_COUNTS}
        out.update(stage1_lines=int(round(acc.get("macro/lines", 0.0))), stage1_plies=int(round(acc.get("macro/plies", 0.0))))
        return out

    @staticmethod
    def progress(t: dict[str, int]) -> str:
        """`totals`' counts as a play's progress line holds them."""
        return (f"staged: {t['roots']:,} macro roots: not sent {t['not_sent']:,}, none led {t['stay_noled']:,}, led and failed "
                f"{t['stay_led']:,}, confirmed {t['confirmed']:,}, bad {t['bad']:,}; lines (rows): stage 1 {t['stage1_lines']:,} "
                f"({t['stage1_plies']:,}), screen {t['screen_lines']:,} ({t['screen_plies']:,}), confirmation "
                f"{t['confirm_lines']:,} ({t['confirm_plies']:,})")


# ---- the asynchronous macro search (module docs "The asynchronous macro search") --------------------------------------------


@dataclasses.dataclass
class AsyncBatch:
    """One cohort's finalized roots (the out-of-combat roots of one `Lookahead.improve` call), as `_macro_gen` would have
    returned them in lockstep: ``t`` the ring slot of their call, ``envs [R]`` (ascending; numpy), ``envs_t`` the same on the
    device, ``score [R, A]`` (the target score: ``l / T + beta_macro * q_bar`` on the legal options, ``l`` elsewhere),
    ``v_improved [R]`` (the improved root value, `improved_value` over the options with a searched q), ``macro`` (the cohort's
    `Lookahead.last_macro` dict: ``envs``, ``expand``, ``q_k``, ``lines``, and ``worlds``/``expanded`` under K by kind or the
    expansion: what `rollout_trace.compact_macro` reads), ``valued [R, A]`` (the options with a searched q), ``age`` (the
    calls from the cohort's enqueue to its finalize; 0 in the same call), ``q_m [R, A]`` (``q_bar`` at every legal option, 0
    where illegal: what lockstep's `Lookahead.q_legal`
    holds at the macro rows) and ``legal [R, A]`` (the roots' legal options). The trainer's late writes take the batch
    (`ppo.write_async_targets`: one index_put per cohort for the targets and values, the rollout trace's and the online
    advantage targets' rows on the same cohort: `rollout_trace.RolloutTrace.late_macro`, `advantage_online.OnlineTargets.late_macro`)."""

    t: int
    envs: np.ndarray
    envs_t: torch.Tensor
    score: torch.Tensor
    v_improved: torch.Tensor
    macro: dict
    valued: torch.Tensor
    age: int
    q_m: torch.Tensor
    legal: torch.Tensor


@dataclasses.dataclass
class AsyncRoot:
    """One finalized out-of-combat root (`Lookahead.drain_async`): ``t`` the ring slot of its call, ``env``, ``score`` (float32
    ``[A]`` on the device: its row of its batch's), ``v_improved``, ``q_k`` (``[W, A]`` on the host: each option's value on
    each of the root's worlds, NaN where not an option or past the root's own worlds), ``expand`` (bool ``[A]``, the options
    expanded), ``worlds``, ``expanded`` (the adaptive expansion fired), ``lines`` (its lines' fields, `rollout_trace.compact_macro`'s:
    ``env``, ``root`` (the world), ``action``, ``plies``, ``reason``, ``combat_plies``, ``entered_fight``, ``fights``, ``in_fight``,
    ``err``, and ``at_elite_boss`` under the dynamic leaf; numpy, sliced from the batch's on request), and ``batch``/``row``
    locating it in its cohort's `AsyncBatch`."""

    t: int
    env: int
    score: torch.Tensor
    v_improved: float
    q_k: torch.Tensor
    expand: torch.Tensor
    worlds: int
    expanded: bool
    batch: AsyncBatch
    row: int

    @property
    def lines(self) -> dict:
        ln = self.batch.macro["lines"]
        sel = np.asarray(ln["env"]) == self.env
        return {k: np.asarray(v)[sel] for k, v in ln.items()}


class _OpenLines:
    """The engine's open set (module docs "The asynchronous macro search"): one row per open out-of-combat line, a struct of
    arrays in line order (the cohorts in enqueue order, each cohort's lines ascending), grown by concatenation as cohorts'
    wave-1 rows arrive and compacted as lines close. Per line: its pool slot (stepped in place), its cohort and line index,
    `Lookahead._to_combat_start_gen`'s accounting (the accumulated return ``ret`` and the discount ``disc`` of the next
    value, float32 as there; ``length`` the plies, the root option included; ``ooc`` the plies out of combat, the cap's
    count; ``fp`` the plies in fights; ``inf`` whether it is playing a fight out; ``fights`` the fights it played into), and
    its current row, the last wave's (``v`` the leaf value, ``act`` the policy's next action, ``turn``, the reward state
    ``h0``/``paid``, and where the settings carry them the hallway flag ``hall``, the key flags ``keys`` and the ``floor``),
    and under the waypoint close (module docs "The waypoint close"; None otherwise) `Lookahead._to_combat_start_gen`'s
    waypoint accounting (``kind`` the current row's kind; ``to_map`` whether the line runs to the next MAP node and ``to_why`` the close it takes there, ``wp_n``
    the waypoints it passed and ``wp_ret``/``wp_disc``/``wp_v`` the return, discount and W at the last, ``wp_plies`` its plies
    past its fight's end, ``wp_mark`` whether its current row is a waypoint, and under the dynamic leaf ``eb`` whether its close
    condition was met at an ELITE or a BOSS fight's end, kept until it closes), under the one room close and the waypoint log
    ``armed`` (whether the line has left its root's own map selection screen) and ``sel`` (whether its current row is a map
    selection screen: module docs "The one room close"), and under the waypoint log ``log_n`` and ``log_rooms``, the MAP rows
    and the map selection screens logged for the line so far (module docs "The waypoint log"). ``ooc_now`` is set at a
    launch: which rows stood out of combat before the wave."""

    FIELDS = ("slot", "cid", "line", "ret", "disc", "length", "ooc", "fp", "inf", "fights", "v", "act", "turn")
    OPTIONAL = ("h0", "paid", "hall", "keys", "floor", "kind", "to_map", "to_why", "wp_n", "wp_ret", "wp_disc", "wp_v", "wp_plies", "wp_mark",
                "wp_yp", "yp_mark", "eb", "ract", "log_n", "armed", "sel", "log_rooms")

    def __init__(self):
        self.n = 0
        for f in self.FIELDS + self.OPTIONAL:
            setattr(self, f, None)
        self.ooc_now: np.ndarray | None = None

    def append(self, rows: dict) -> None:
        """Rows of new open lines (the dict keyed as the fields; an optional field None where the settings carry none)."""
        k = len(rows["slot"])
        if self.n == 0:
            for f in self.FIELDS + self.OPTIONAL:
                setattr(self, f, rows[f])
        else:
            for f in self.FIELDS:
                setattr(self, f, np.concatenate([getattr(self, f), rows[f]]))
            for f in self.OPTIONAL:
                have, new = getattr(self, f), rows[f]
                if (have is None) != (new is None):  # the settings are fixed within a window (the flush empties the set between)
                    raise RuntimeError(f"the open lines carry {f!r} {'with' if have is not None else 'without'} the new rows {'with' if new is not None else 'without'} it")
                if have is not None:
                    setattr(self, f, np.concatenate([have, new]))
        self.n += k

    def current(self, w: dict) -> None:
        """The rows' current row from the wave ``w`` that stepped them (its rows in the set's order)."""
        self.v, self.act, self.turn = w["v"], w["_acts"], w["turn"]
        self.h0, self.paid = w["h0"], w["paid"]
        self.hall, self.keys, self.floor = w.get("hall"), w.get("keys"), w.get("floor")
        if self.kind is not None:  # (the waypoint close reads the current row's kind: the MAP node)
            self.kind = w["kind"]
        if self.sel is not None:  # (the one room close and the waypoint log: the current row a map selection screen)
            self.sel = w["select"]

    def compact(self, keep: np.ndarray) -> None:
        """Drops the rows where ``keep`` is False (the closed lines)."""
        for f in self.FIELDS + self.OPTIONAL:
            a = getattr(self, f)
            if a is not None:
                setattr(self, f, a[keep])
        self.n = int(keep.sum())


class _Cohort:
    """One `Lookahead.improve` call's out-of-combat roots in the engine (module docs "The asynchronous macro search"): their
    `Lookahead._macro_setup` dict ``su`` (the roots, options and first line table), what the finalize needs from the call
    (the roots' masked logits ``ml_t`` on the device; on the host the values ``v_np``, the second set's
    error fallback, and the logits ``ml_np``, the expansion's "score" pair, read at the settle from the call's copies
    ``v_src``/``ml_src``, `MacroAsync._read_roots`; the roots' reward state ``h0``/``paid`` and the tax's and the keys' parent
    fields as the call's ring slot held them), the per-line arrays `Lookahead._macro_finish` reads (``q``, ``length``,
    ``reason``, ``fp``, ``fights``, ``stood``, ``at_eb``, ``err``; the first set's ``n1`` lines, the expansion's second set
    appended), the lines still open (``open``), the phase (1: the first sets run; 2: the second sets; 3: done), the
    expansion's verdicts, a launched wave 1 not yet merged (``w1``, its lines from ``w1_base``) and the roots' extra worlds'
    slots (``root_ids``: K to M - 1, idle) until the first sets close; under the waypoint log (module docs "The waypoint
    log"; None otherwise) ``wplog``, its lines' records wave by wave (`Lookahead._wp_log_note`'s, ``line`` the cohort's), and
    per line the outcome code its close ended on (``lout``, -1: the episode went on) and whether the Heart was killed there
    (``lheart``)."""

    __slots__ = ("cid", "t", "call", "su", "ml_t", "ml_np", "ml_src", "v_np", "v_src", "tax", "key", "h0", "paid", "lo", "lk", "le",
                 "q", "length", "reason", "fp", "fights", "stood", "at_eb", "err", "open", "phase", "expanded", "would", "n1", "lines2", "w1",
                 "w1_base", "root_ids", "wpp", "wpn", "wpyp", "ract", "forka", "wplog", "lout", "lheart")

    def __init__(self, cid: int, t: int, call: int, su: dict, dyn: bool, wp: bool = False, fork: bool = False, log: bool = False):
        self.cid, self.t, self.call, self.su = cid, t, call, su
        self.lo, self.lk, self.le = su["lo"], su["lk"], su["le"]
        n = len(self.lo)
        self.n1, self.lines2, self.open, self.phase = n, 0, 0, 1
        self.q = np.zeros(n, dtype=np.float32)
        self.length = np.ones(n, dtype=np.int64)
        self.reason = np.full(n, OPEN, dtype=np.int64)
        self.fp = np.zeros(n, dtype=np.int64)
        self.fights = np.zeros(n, dtype=np.int64)
        self.stood = np.zeros(n, dtype=bool)
        self.at_eb = np.zeros(n, dtype=bool) if dyn else None
        # The waypoint close (module docs "The waypoint close"): per line its plies past its fight's end and the waypoints passed.
        self.wpp = np.zeros(n, dtype=np.int64) if wp else None
        self.wpn = np.zeros(n, dtype=np.int64) if wp else None
        self.wpyp = np.zeros(n, dtype=bool) if wp else None  # (a y' passed after the last MAP node: the stats' split)
        # The fork close (module docs "The fork close"): the roots' acts by env (the call's ring row, set by the enqueue) and per
        # line whether a new act's first map choice closed it.
        self.ract = None
        self.forka = np.zeros(n, dtype=bool) if fork else None
        self.wplog = [] if log else None  # the waypoint log: the lines' records, a dict of arrays per wave
        self.lout = np.full(n, -1, dtype=np.int64) if log else None  # (and the lines' episode ends)
        self.lheart = np.zeros(n, dtype=bool) if log else None
        self.err = np.zeros(n, dtype=bool)
        self.expanded = np.zeros(len(su["envs"]), dtype=bool)
        self.would = None
        self.w1, self.w1_base = None, 0
        self.ml_t = self.ml_np = self.ml_src = self.v_np = self.v_src = self.h0 = self.paid = self.root_ids = None
        self.tax = self.key = {}

    def extend(self, lo2: np.ndarray, lk2: np.ndarray, le2: np.ndarray) -> None:
        """The expansion's second set appended to the line table (its per-line arrays at their birth values)."""
        n2 = len(lo2)
        self.lo, self.lk, self.le = np.concatenate([self.lo, lo2]), np.concatenate([self.lk, lk2]), np.concatenate([self.le, le2])
        self.q = np.concatenate([self.q, np.zeros(n2, dtype=np.float32)])
        self.length = np.concatenate([self.length, np.ones(n2, dtype=np.int64)])
        self.reason = np.concatenate([self.reason, np.full(n2, OPEN, dtype=np.int64)])
        for f in ("fp", "fights") + (("wpp", "wpn") if self.wpp is not None else ()):
            setattr(self, f, np.concatenate([getattr(self, f), np.zeros(n2, dtype=np.int64)]))
        for f in ("stood", "err") + (("at_eb",) if self.at_eb is not None else ()) + (("forka",) if self.forka is not None else ()) \
                + (("wpyp",) if self.wpyp is not None else ()) + (("lheart",) if self.lheart is not None else ()):
            setattr(self, f, np.concatenate([getattr(self, f), np.zeros(n2, dtype=bool)]))
        if self.lout is not None:
            self.lout = np.concatenate([self.lout, np.full(n2, -1, dtype=np.int64)])
        self.lines2 = n2


class MacroAsync:
    """The asynchronous macro search's engine (module docs "The asynchronous macro search"), owned by a `Lookahead` under
    ``macro_async``: the out-of-combat roots of every call are **enqueued** (`enqueue`: `Lookahead._macro_setup` and wave 1,
    as `_macro_gen` begins a call) into a cohort, their lines run in **waves over every open line of every cohort**
    (`gen`, a generator for `Lookahead._interleave` beside the combat sets: each turn resolves the previous wave, applies
    `_to_combat_start_gen`'s bookkeeping to its rows, closes lines and releases their slots, merges the fresh wave 1s, settles
    the cohorts whose lines all closed, and launches the next wave while the budget rule says so), and a cohort whose last
    line closed is **finalized** by `Lookahead._macro_finish` exactly as `_macro_gen` ends a call (the expansion's rule on its
    first sets, the second set as one more wave 1, then ``q_bar``, the score, the improved value and
    the diagnostics over the cohort's lines together: the lockstep arithmetic and sums, so the finish-everything mode is
    lockstep bit for bit). The budget rule: another wave in a call while the open set holds at least ``macro_async_rows``
    lines or more than ``macro_async_max_lines`` lines are held (open or closed, awaiting their cohort), at least one wave a
    call while any line is open; it is tested before a turn's resolve, so the wave launched last in a call stays in flight
    into the next, never waited for in its own call (its pass overlaps what follows up to the step's first synchronization
    of the stream: the trainer's copy of the actions to the host), resolved by that call's first turn. `Lookahead.flush_async`
    runs `gen` without the rule."""

    def __init__(self, la: "Lookahead"):
        self.la = la
        self.rows_min, self.max_lines = la.macro_async_rows, la.macro_async_max_lines
        self.open = _OpenLines()
        self.cohorts: dict[int, _Cohort] = {}
        self.fresh: list[_Cohort] = []  # cohorts with a launched, unmerged wave 1, in launch order
        self.pending: _Wave | None = None  # the last in-place wave, launched and not yet resolved
        self.done: list[AsyncRoot] = []  # the finalized roots since the last drain
        self.call_no = 0
        # The output blocks: the in-place waves' (lockstep's macro block) and the wave 1s' apart, since a wave 1 is launched
        # while an in-place wave may still be in flight (a block is written by the pool only once its last wave was waited for).
        self.g_wave, self.g_w1 = la.groups, la.groups + 1
        self._cid = 0
        self._reset()

    # -- the call's diagnostics
    def _reset(self) -> None:
        self._fin_stats: dict[str, float] = {}
        self._waves = self._rows = self._fin = self._enq = 0
        self._age_sum = self._age_max = 0
        self._host_s = self._enqueue_s = 0.0

    def begin_call(self, advance: bool = True) -> None:
        """A call begins: its counters reset (``advance``: the call count moves, the roots' age unit; a flush keeps it)."""
        if advance:
            self.call_no += 1
        self._reset()

    def call_stats(self) -> dict[str, float]:
        """The call's ``async/*`` diagnostics with the roots finalized in it (their ``kind/*`` and ``macro/*``, ``macro/roots``
        included, summed over the cohorts, the ``*_max`` keys by their maximum): ``open_lines`` (open after the call), ``held_lines`` (every
        unfinalized cohort's), ``open_rows`` (the rows the call's in-place waves stepped), ``waves``, ``enqueued_roots``,
        ``finalized_roots``, ``age_steps_sum``/``age_steps_max`` (`RATIOS`' ``age_steps``), ``pool_live``, ``cohorts``, and the
        seconds of the engine's own host bookkeeping (``host_s``) and of the enqueue (``enqueue_s``: the determinization, the
        options and wave 1's launch)."""
        out = dict(self._fin_stats)
        out.update({
            "async/open_lines": float(self.open.n), "async/held_lines": float(self.held_lines()), "async/open_rows": float(self._rows),
            "async/waves": float(self._waves), "async/enqueued_roots": float(self._enq), "async/finalized_roots": float(self._fin),
            "async/age_steps_sum": float(self._age_sum), "async/age_steps_max": float(self._age_max),
            "async/pool_live": float(self.la.env.pool_live), "async/cohorts": float(len(self.cohorts)),
            "async/host_s": self._host_s, "async/enqueue_s": self._enqueue_s,
        })
        return out

    def _add_stats(self, stats: dict[str, float]) -> None:
        for k, v in stats.items():
            self._fin_stats[k] = max(self._fin_stats.get(k, v), v) if k.endswith("_max") else self._fin_stats.get(k, 0.0) + v

    # -- the state
    def active(self) -> bool:
        """Whether anything is open: cohorts (lines open or closed, awaiting their finalize), a fresh wave 1 or a wave in flight."""
        return bool(self.cohorts) or bool(self.fresh) or self.pending is not None or self.open.n > 0

    def held_lines(self) -> int:
        return sum(len(co.q) for co in self.cohorts.values())

    def wants_wave(self) -> bool:
        """The budget rule (module docs): another wave while the open set holds at least ``macro_async_rows`` lines, or more
        than ``macro_async_max_lines`` lines are held."""
        return self.open.n >= self.rows_min or self.held_lines() > self.max_lines

    def release(self, ids) -> None:
        """The slots ``ids`` given back to the pool (`VecEnv.pool_release`; each slot once: a line's at its close, a cohort's
        roots' once its wave 1s cloned them, a refused root's at the enqueue)."""
        ids = np.asarray(ids, dtype=np.uint32).reshape(-1)
        if len(ids):
            self.la.env.pool_release(ids)

    # -- the enqueue
    def enqueue(self, ring, slot: int, ml: torch.Tensor, v_root: torch.Tensor, envs: np.ndarray, seeds: np.ndarray, stats: dict):
        """The call's out-of-combat roots ``envs`` into a cohort: `Lookahead._macro_setup` (every world a root may need
        determinized now: the env moves on), the roots' reward state captured and their logits' and values' host copies kept
        for the settle (`_read_roots`), wave 1 launched and the first sets' root slots released (cloned; the extra worlds'
        kept in ``root_ids`` for `_settle`), the enqueue's diagnostics (``macro/undeterminized`` and ``kind/*/options``;
        ``macro/roots`` comes with the finalize) into ``stats``. Returns ``(envs_t, legal)`` of the roots
        enqueued (the acting rows' index), or None when none could be determinized."""
        la = self.la
        t0 = time.perf_counter()
        su = la._macro_setup(ring, slot, envs, seeds, stats, all_worlds=True)
        self.release(su["bad_ids"])  # (lockstep leaves a refused root's slots to the pool's clear)
        envs = su["envs"]
        if len(envs) == 0:
            self._enqueue_s += time.perf_counter() - t0
            return None
        envs_t = su["envs_t"]
        co = _Cohort(self._cid, slot, self.call_no, su, la._close_rooms is not None, la._wp_on, la.macro_fork, la._wp_on and la.macro_wp_log)
        self._cid += 1
        if la.macro_fork:  # the fork close: the roots' acts as the call's ring row holds them (a line's root is its env's row)
            co.ract = ring["scalars"][slot][:, la.col_act].copy()
        co.ml_t = ml[envs_t]  # (a gather: the cohort's own rows)
        # The roots' values (the second set's error fallback; the first set's reads the call's through ("root", le), resolved
        # in this call) and logits (the expansion's prior) on the host are read at the settle (`_read_roots`), from the call's
        # copies behind their events (`_roots`, `_root_logits_d2h`: fresh pinned buffers per call): those copies sit on the
        # stream behind the wave left in flight by the call before, and a wait for them here would put that pass before wave 1.
        # Without an event (the CPU path, or no pinning) the copy is done: read now, as before.
        co.v_src = la._vroot
        if la.macro_k_max > 0 and la.macro_beta > 0:
            h = la._ml_host
            co.ml_src = (h[1], h[2]) if h is not None and h[0] is ml else (la._root_logits(ml), None)  # (the latter: a blocking copy, as lockstep's)
        if co.v_src[1] is None and (co.ml_src is None or co.ml_src[1] is None):
            self._read_roots(co)
        # The roots' reward state and parent fields as the call holds them (`self.h0`/`self.paid` move at every `advance`, the
        # tax tracker's flags with the envs): the wave 1s of both sets take theirs from here.
        co.h0, co.paid = _take(la.h0, envs), _take(la.paid, envs)
        co.tax, co.key = la._tax_root(ring, slot, envs, macro=True), la._key_root(ring, slot, envs, macro=True)
        self._launch_w1(co, su["roots"][su["j"][co.lo], co.lk], su["a"][co.lo], co.lo, ("root", co.le))
        # The roots' slots: the first sets' are cloned (`pool_expand` returned with the children made) and released now; the
        # expansion's extra worlds (K to M - 1) stay until the cohort's first sets close (`_settle`: cloned by the second set's
        # wave 1, or released unused).
        roots, col = su["roots"], np.arange(su["roots"].shape[1])[None, :]
        first = col < su["k_root"][:, None]
        self.release(roots[first])
        co.root_ids = roots[~first & (col < su["w_det"][:, None])]
        self.cohorts[co.cid] = co
        # The enqueue's diagnostics (lockstep writes them with the call's finish: the same numbers; ``macro/roots`` comes with
        # the finalize, the denominator of its ratios; ``async/enqueued_roots`` counts the roots here).
        kinds, R = su["kinds"], len(envs)
        n_exp = np.bincount(su["j"], minlength=R)
        for code in np.unique(kinds):
            name, at = la.kind_names[code], kinds == code
            stats[f"kind/{name}/options"] = float(n_exp[at].sum())
        self._enq += R
        self._enqueue_s += time.perf_counter() - t0
        return envs_t, su["legal"]

    def _read_roots(self, co: _Cohort) -> None:
        """The cohort's roots' values ``v_np`` and logits ``ml_np`` on the host from the call's copies (`enqueue`: ``v_src``,
        ``ml_src`` as ``(host, event)``): a wait on each event (long past by the settle: the roots' pass preceded every wave of
        their call; the profile's ``roots_v``/``roots_ml`` sites), then the roots' rows."""
        envs = co.su["envs"]
        if co.v_np is None:
            co.v_np = self._host(co.v_src, "roots_v")[envs]
        if co.ml_np is None and co.ml_src is not None:
            co.ml_np = self._host(co.ml_src, "roots_ml")[envs]
        co.v_src = co.ml_src = None

    def _host(self, src, site: str) -> np.ndarray:
        host, ev = src
        if ev is not None:
            if self.la.prof is None:
                ev.synchronize()
            else:
                self.la.prof.wait_event(site, ev)
        return host.numpy() if torch.is_tensor(host) else np.asarray(host)

    def _launch_w1(self, co: _Cohort, parents: np.ndarray, actions: np.ndarray, lo_set: np.ndarray, vfb) -> None:
        """A line set's wave 1 (the root options on the roots' clones: `_macro_gen`'s `_expand` call, the per-root fields the
        cohort captured) launched on the wave-1 block, the block's earlier wave resolved first; the cohort goes to ``fresh``."""
        la = self.la
        for c in self.fresh:  # the block is reused: its last wave's pass must have read it (the one wait each; rare: two wave 1s a turn)
            la._resolve(c.w1)
        idx = co.su["j"][lo_set]  # each line's root
        kw = {}
        if co.tax:
            turn, hall = co.tax["tax_parent"]
            kw["tax_parent"] = (turn[idx], hall[idx])
        if co.key:
            kw["key_parent"] = co.key["key_parent"][idx]
        co.w1 = la._expand(parents, actions, _take(co.h0, idx), _take(co.paid, idx), vfb, split=co.su["rollout"] or len(parents) > MACRO_WHOLE_MAX,
                           g=self.g_w1, wave=("macro", 0), **kw)
        self.fresh.append(co)

    # -- the waves
    def gen(self, budget: bool):
        """The engine's turns (`_interleave`): each tests the budget rule (``budget``: after a launch, before the resolve: the
        rule's counts only shrink across one, so this launches at most one wave more than a check after it would), absorbs
        the wave in flight and the fresh wave 1s, settles and finalizes cohorts, and launches the next wave over every open
        line (``budget`` False: until nothing is open); it yields after each launch (and while only fresh wave 1s wait for
        their passes). A wave launched by the call's last turn stays in flight, never waited for in its call (resolved by the
        next call's first turn, or the flush's); a fresh wave 1 may stay unmerged the same way (`_launch_w1` resolves it
        before its block is written again)."""
        launched = False
        while True:
            if budget and launched and not self.wants_wave():
                break  # the wave launched last stays in flight (``pending``; a fresh wave 1 too): the next call's first turn resolves it
            self.absorb()
            if self.open.n == 0:
                if not self.fresh:
                    break
                yield  # the fresh wave 1s' passes run (and the combat set takes a turn)
                continue
            if not self.launch():  # every open line stopped at the cap or the ceiling: nothing to step
                continue
            launched = True
            yield

    def absorb(self) -> None:
        """The wave in flight resolved (the one wait) and its rows' bookkeeping done, the fresh wave 1s resolved and their open
        lines merged, the cohorts whose lines all closed settled (the expansion, the finalize)."""
        if self.pending is not None:
            w, self.pending = self.pending, None
            self.la._actions(w)
            self._after_wave(w)
        if self.fresh:
            fresh, self.fresh = self.fresh, []
            for co in fresh:
                self._merge(co)
        self._settle()

    def _merge(self, co: _Cohort) -> None:
        """A cohort's wave 1 resolved and read as `_to_combat_start_gen` reads it: the close reasons of its rows (a line closed
        at wave 1 keeps wave 1's ``q``), the fights entered, and the open rows appended to the open set."""
        la, w1 = self.la, co.w1
        co.w1 = None
        la._actions(w1)  # the resolve (the wait for its leaf pass)
        t0 = time.perf_counter()
        base, n = co.w1_base, len(w1["ids"])
        rollout = co.su["rollout"]
        reason = la._close_reasons(w1, np.zeros(n, dtype=bool) if rollout else None)
        inf = np.zeros(n, dtype=bool)
        fights = np.zeros(n, dtype=np.int64)
        if rollout:
            enter = (reason == OPEN) & np.isin(w1["kind"], la.combat_codes) & (w1["turn"] > 0)
            inf |= enter
            fights += enter
        sl = slice(base, base + n)
        ract = None
        # The one room close and the waypoint log: each line's flag after its root's step (`Lookahead._line_armed`).
        armed = la._line_armed(co.su, co.lo[sl]) if la.macro_one_room or la.macro_wp_log else None
        if la.macro_fork:  # the fork close (`Lookahead._to_combat_start_gen`'s wave 1): a new act's first MAP node closes at once
            ract = co.ract[co.le[sl]]
            co.forka[sl] = la._fork_close(reason, w1, fights, ract, inf, armed)
        elif la.macro_one_room:  # the one room close (its wave 1): an armed line standing at a map selection screen closes there
            la._fork_close(reason, w1, fights, None, inf, armed)
        seen = rooms = None
        if co.wplog is not None:  # the waypoint log (`Lookahead._to_combat_start_gen`'s wave 1): its MAP rows, W there on the host
            seen, rooms = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
            rec = la._wp_log_note(w1, np.arange(n), reason, w1["r"], np.ones_like(w1["r"]) * la.gamma, np.ones(n, dtype=np.int64), fights, seen,
                                  armed, rooms)
            if rec is not None:
                rec["w"] = w1["v"][rec.pop("_rows")]
                rec["line"] += base
                co.wplog.append(rec)
            _line_ends(co.lout, co.lheart, w1, base + np.arange(n), reason)
        co.q[sl] = w1["q"]
        co.err[sl] = w1["err"]
        co.reason[sl] = reason
        co.fights[sl] = fights
        co.stood[sl] = inf
        closed = reason != OPEN
        self.release(w1["ids"][closed])
        op = np.flatnonzero(~closed)
        if len(op):
            ret = w1["r"][op]
            k = len(op)
            wp = {f: None for f in ("kind", "to_map", "to_why", "wp_n", "wp_ret", "wp_disc", "wp_v", "wp_plies", "wp_mark", "wp_yp", "yp_mark", "eb", "ract",
                                    "log_n", "armed", "sel", "log_rooms")}
            if la._wp_on:  # the waypoint close (module docs): wave 1's rows stand at a waypoint only at a MAP node
                wp = {"kind": w1["kind"][op], "to_map": np.zeros(k, dtype=bool), "to_why": np.full(k, OPEN, dtype=np.int64), "wp_n": np.zeros(k, dtype=np.int64),
                      "wp_ret": np.zeros(k, dtype=np.float32), "wp_disc": np.zeros(k, dtype=np.float32), "wp_v": np.zeros(k, dtype=np.float32),
                      "wp_plies": np.zeros(k, dtype=np.int64), "wp_mark": la._wp_rows(w1, np.zeros(n, dtype=bool))[op],
                      "wp_yp": np.zeros(k, dtype=bool), "yp_mark": np.zeros(k, dtype=bool),  # (wave 1 stands at no y': no fight yet)
                      "eb": np.zeros(k, dtype=bool) if la._close_rooms is not None else None,
                      "ract": None if ract is None else ract[op],  # (the fork close: each line's root's act)
                      "log_n": None if seen is None else seen[op],  # (the waypoint log: the MAP rows logged per line)
                      "log_rooms": None if rooms is None else rooms[op],  # (and the map selection screens)
                      # (the one room close and the log: off its root's map selection screen; the current row one)
                      "armed": None if armed is None else armed[op], "sel": None if armed is None else w1["select"][op]}
            self.open.append({
                "slot": w1["ids"][op], "cid": np.full(k, co.cid, dtype=np.int64), "line": base + op,
                "ret": ret, "disc": np.ones_like(ret) * la.gamma, "length": np.ones(k, dtype=np.int64),
                "ooc": np.zeros(k, dtype=np.int64), "fp": np.zeros(k, dtype=np.int64), "inf": inf[op], "fights": fights[op],
                "v": w1["v"][op], "act": w1["_acts"][op], "turn": w1["turn"][op], "h0": _take(w1["h0"], op), "paid": _take(w1["paid"], op),
                "hall": _take(w1.get("hall"), op), "keys": _take(w1.get("keys"), op), "floor": _take(w1.get("floor"), op), **wp,
            })
            co.open += len(op)
        self._host_s += time.perf_counter() - t0

    def launch(self) -> bool:
        """The next in-place wave over every open line (`_to_combat_start_gen`'s turn: the lines at the cap or the ceiling
        valued where they stand and closed first; the rest stepped by the policy's next action, `Lookahead._expand` in place,
        the wave left in flight as ``pending``). False when every open line stopped (nothing launched)."""
        la, o = self.la, self.open
        t0 = time.perf_counter()
        rollout = la.macro_leaf == "fight_end"
        # Out of combat (every line under combat_start, which never acts in a fight) a ply counts toward the cap; a line at the
        # cap there, or at the ceiling anywhere, takes the critic where it stands.
        ooc_now = (o.turn == 0) if rollout else np.ones(o.n, dtype=bool)
        at_cap = ooc_now & (o.ooc >= la.macro_max_plies)
        wp_on = la._wp_on
        if wp_on:  # the waypoint close (`Lookahead._to_combat_start_gen`'s turn: the record, the cap's run to the next MAP node)
            m = o.wp_mark
            if m.any():
                o.wp_ret[m], o.wp_disc[m], o.wp_v[m] = o.ret[m], o.disc[m], o.v[m]
                o.wp_n[m] += 1
            o.wp_yp[o.yp_mark] = True  # (the stats' split: a y' passed after the last MAP node)
            o.wp_yp[ooc_now & (o.kind == la._map_code)] = False
            if la._map_close:  # the fork close and the one room close: the cap never closes a line (the ceiling alone bounds it)
                at_cap = np.zeros(o.n, dtype=bool)
            else:
                at_map = ooc_now & (o.kind == la._map_code)
                run_on = at_cap & ~at_map & ~o.to_map
                o.to_map[run_on] = True
                o.to_why[run_on] = CAP
                at_cap = at_cap & at_map
        stop = at_cap | (o.length >= la.macro_ceiling)
        if stop.any():
            s = np.flatnonzero(stop)
            q = o.ret[s] + o.disc[s] * o.v[s]
            if wp_on:  # the ceiling under the waypoint close: the last waypoint passed, else the rewards alone
                c = np.flatnonzero(~at_cap[s])
                has = o.wp_n[s[c]] > 0
                L = s[c[has]]
                q[c[has]] = o.wp_ret[L] + o.wp_disc[L] * o.wp_v[L]
                f = c[~has]
                q[f] = o.ret[s[f]]
                f = f[o.turn[s[f]] > 0]
                if o.floor is not None and len(f):  # (the floor refund at a loss in a fight, as the x0-free rule prices it)
                    q[f] = q[f] + o.disc[s[f]] * la.macro_rule.lost_value(o.floor[s[f]])
            elif not la.w_at_x0:  # the x0-free critic has no combat-row domain: a line cut in a fight is its rewards alone
                f = np.flatnonzero(o.turn[s] > 0)
                if len(f):
                    qf = o.ret[s[f]]
                    if o.floor is not None:  # the floor refund: a loss there pays back the floors' credit (`lost_value`)
                        qf = qf + o.disc[s[f]] * la.macro_rule.lost_value(o.floor[s[f]])
                    q[f] = qf
            self._close(s, q, np.where(at_cap[s], CAP, CEILING), None if o.eb is None else o.eb[s])
            o.compact(~stop)
            ooc_now = ooc_now[~stop]
            self._settle()
            if o.n == 0:
                self._host_s += time.perf_counter() - t0
                return False
        o.ooc_now = ooc_now
        kw = {}
        if rollout and la.chains != "semi" and la.turn_cost > 0:  # the step chain: a fight's steps pay the combat turn cost
            kw["parent_turn"] = o.turn
        if getattr(la, "potion_tax", 0.0) and la.chains != "semi":  # `_tax_kw`'s rows: the lines' own turn and hallway flag
            kw["tax_parent"] = (o.turn, o.hall)
        if la._pays_keys(True) and o.keys is not None:  # `_key_kw`'s rows
            kw["key_parent"] = o.keys
        self._host_s += time.perf_counter() - t0
        self.pending = la._expand(o.slot, o.act, o.h0, o.paid, o.v, in_place=True, split=rollout or o.n > MACRO_WHOLE_MAX, g=self.g_wave,
                                  wave=("macro", 1), **kw)
        self._waves += 1
        self._rows += o.n
        return True

    def _after_wave(self, w: _Wave) -> None:
        """A resolved in-place wave's rows (the open set's, in order) through `_to_combat_start_gen`'s per-ply bookkeeping:
        the plies counted, the reward accumulated at the ply's discount, the close reasons, the fights entered or left, the
        closed lines valued (the leaf's value at the next discount, a terminal's dropped, an errored step the value at the
        parent) and closed, the open rows' current row updated."""
        la, o = self.la, self.open
        t0 = time.perf_counter()
        rollout, nf = la.macro_leaf == "fight_end", la.macro_fights
        ooc_now = o.ooc_now
        o.length += 1
        o.ooc += ooc_now
        o.fp += ~ooc_now
        # An errored step says nothing: the parent's value at the parent's depth (t), its own reward left out.
        at_parent = o.ret + o.disc * o.v
        # r_t at gamma^t, then the leaf's value at gamma^(t + 1) (`disc` is gamma^t before the update).
        o.ret += o.disc * w["r"]
        o.disc = o.disc * la.gamma
        rs = la._close_reasons(w, o.inf if rollout else None, (o.fights >= nf) if nf > 1 else None)
        eb = ((rs == FIGHT_END) & np.isin(w["room"], la._close_rooms)) if la._close_rooms is not None else None
        fa = None
        if o.armed is not None:  # (a map choice taken at a map selection screen: the line has left its root's screen)
            o.armed = la._arm(o.armed, o.sel, o.act)
        if la._map_close:
            # The fork close (`Lookahead._to_combat_start_gen`'s turn): no close at a fight's end, the forks' and new acts' closes;
            # the one room close: no close at a fight's end, an armed line's first map selection screen's (no act rule: ``fa``
            # stays None).
            was = o.inf.copy()
            by_act = la._fork_close(rs, w, o.fights, o.ract, o.inf, o.armed)
            fa = by_act if la.macro_fork else None
            o.wp_mark = (rs == OPEN) & la._wp_rows(w, was)
            o.yp_mark = (rs == OPEN) & la._wp_yp(w, was)
        elif la.macro_waypoint:  # the waypoint close (`Lookahead._to_combat_start_gen`'s turn): the runs to the next MAP node
            if eb is not None:  # (the dynamic leaf's flag kept per line: the close condition met at such a fight's end, the close later)
                o.eb |= eb
                eb = o.eb
            was = o.inf.copy()
            o.wp_plies += o.to_map
            la._wp_close(rs, w, o.to_map, o.to_why, o.inf)
            o.wp_mark = (rs == OPEN) & la._wp_rows(w, was)
            o.yp_mark = (rs == OPEN) & la._wp_yp(w, was)
        if rollout:  # a fight's decision a line plays on at: in the fight from here (a new one where it was not)
            if nf > 1:  # a fight before the N-th over: the line goes on out of combat, toward the next fight
                over = (rs == OPEN) & o.inf & (w["turn"] == 0) & ~np.isin(w["kind"], la.combat_codes)
                o.inf[over] = False
            enter = (rs == OPEN) & np.isin(w["kind"], la.combat_codes) & (w["turn"] > 0) & ~o.inf
            o.inf[enter] = True
            o.fights[enter] += 1
        if o.log_n is not None:  # the waypoint log (`Lookahead._to_combat_start_gen`'s turn): the wave's MAP rows, to their cohorts
            rec = la._wp_log_note(w, np.arange(o.n), rs, o.ret, o.disc, o.length, o.fights, o.log_n, o.armed, o.log_rooms)
            if rec is not None:
                rec["w"] = w["v"][rec.pop("_rows")]
                at = rec["line"]  # (the open set's rows)
                rec["line"], cids = o.line[at], o.cid[at]
                for cid in np.unique(cids):
                    m = cids == cid
                    self.cohorts[cid].wplog.append({f: a[m] for f, a in rec.items()})
            for cid in np.unique(o.cid[rs != OPEN]):  # the closed lines' episode ends, to their cohorts
                co = self.cohorts[cid]
                _line_ends(co.lout, co.lheart, w, o.line, np.where(o.cid == cid, rs, OPEN))
        closed = rs != OPEN
        c = np.flatnonzero(closed)
        if len(c):
            wv, term = w["v"][c], w["term"][c]
            value = o.ret[c] + o.disc[c] * np.where(term, np.zeros_like(wv), wv)
            self._close(c, np.where(w["err"][c], at_parent[c], value), rs[c], None if eb is None else eb[c], None if fa is None else fa[c])
        o.current(w)
        if len(c):
            o.compact(~closed)
        self._host_s += time.perf_counter() - t0

    def _close(self, c: np.ndarray, q: np.ndarray, reason: np.ndarray, eb: np.ndarray | None, fa: np.ndarray | None = None) -> None:
        """The open rows ``c`` closed with their values and reasons: written into their cohorts' per-line arrays (with the
        accounting as it stands; ``fa``, the fork close's act-rule flag per row, into ``forka``), their slots released, their
        cohorts' open counts lowered. The caller compacts the set."""
        o = self.open
        self.release(o.slot[c])
        cids = o.cid[c]
        for cid in np.unique(cids):
            m = cids == cid
            co, rows = self.cohorts[cid], c[m]
            ln = o.line[rows]
            co.q[ln] = q[m]
            co.reason[ln] = reason[m]
            co.length[ln] = o.length[rows]
            co.fp[ln] = o.fp[rows]
            co.fights[ln] = o.fights[rows]
            co.stood[ln] = o.inf[rows]
            if eb is not None:
                co.at_eb[ln] = eb[m]
            if co.wpp is not None:  # the waypoint close: the line's plies past its fight's end and the waypoints it passed
                co.wpp[ln] = o.wp_plies[rows]
                co.wpn[ln] = o.wp_n[rows]
                co.wpyp[ln] = o.wp_yp[rows]
            if fa is not None:  # the fork close: closed by a new act's first map choice
                co.forka[ln] = fa[m]
            co.open -= int(m.sum())

    def _settle(self) -> None:
        """The cohorts whose lines all closed, with no wave 1 waiting: after the first sets the expansion's rule
        (`Lookahead._macro_fire` on the first sets' values, the roots' logits and values read from the call's copies first,
        `_read_roots`; the second set's wave 1 launched for the roots it fires at, the roots' extra worlds' slots released
        either way, cloned or unused); after the second sets, or without one, the finalize."""
        la = self.la
        for cid in list(self.cohorts):
            co = self.cohorts[cid]
            if co.open or co.w1 is not None:
                continue
            if co.phase == 1:
                co.phase = 3
                self._read_roots(co)
                if la.macro_k_max > 0:
                    would, expanded = la._macro_fire(co.su, co.q[: co.n1], lambda co=co: co.ml_np)
                    expanded &= co.su["expand_ok"]  # (a guard: an extra world the determinizer refused, as `_macro_gen` keeps one)
                    co.would, co.expanded = would, expanded
                    if expanded.any():
                        su = co.su
                        lo2, lk2, le2 = la._macro_second(su, expanded)
                        co.extend(lo2, lk2, le2)
                        co.w1_base = co.n1
                        self._launch_w1(co, su["roots"][su["j"][lo2], lk2], su["a"][lo2], lo2, co.v_np[su["j"][lo2]])
                        co.phase = 2
                self.release(co.root_ids)  # the extra worlds (K to M - 1): the second set's wave 1 cloned them, or nothing will
                co.root_ids = None
                if co.phase == 2:
                    continue
            elif co.phase == 2:
                co.phase = 3
            self._finalize(co)

    def _finalize(self, co: _Cohort) -> None:
        """A cohort through `Lookahead._macro_finish` (lockstep's second half, on the cohort's lines together), its score
        (``l / T + beta_macro * q_bar`` on the legal options) and improved root value, its diagnostics (lockstep's, less the
        enqueue's option counts, plus the roots' agreement and gain against the policy per kind), and one `AsyncRoot` per root.
        It runs in the engine's turn right after its own wave's resolve, where `_macro_finish`'s host reads wait for the combat
        set's wave in flight at most; after the interleave they would wait for the wave this call leaves in flight."""
        la = self.la
        t0 = time.perf_counter()
        stats: dict[str, float] = {}
        plies2 = int(co.length[co.n1:].sum()) if co.lines2 else 0
        (envs, q_m, legal_m), info = la._macro_finish(co.su, co.lo, co.lk, co.le, co.q, co.length, co.reason, co.err, co.fp, co.fights, co.stood,
                                                      co.at_eb, co.expanded, co.would, co.n1, co.lines2, plies2, stats,
                                                      wp=None if co.wpp is None else (co.wpp, co.wpn, co.wpyp), fork=co.forka,
                                                      wplog=None if co.wplog is None else _wp_log_table(co.wplog),
                                                      ends=None if co.wplog is None else (co.lout, co.lheart))
        prior = co.ml_t if la.macro_prior_temp == 1.0 else co.ml_t / la.macro_prior_temp
        # (q~ in q's place under the macro cutoff, as lockstep's target: module docs "The macro cutoff (delta)"; the record's
        # ``q_m`` and the improved value keep the raw q)
        score = torch.where(legal_m, prior + la.macro_beta * la._cut_q(q_m, legal_m), co.ml_t)
        valued = info["valued"]
        v_imp = improved_value(score, q_m, valued)
        # The roots' gain and agreement against the policy (lockstep's row means, per root here: `RATIOS`' q_gain and agreement).
        p_old, p_new = torch.softmax(co.ml_t, -1), torch.softmax(score, -1)
        gain = ((p_new - p_old) * torch.where(legal_m, q_m, torch.zeros_like(q_m))).sum(-1)
        agree = co.ml_t.argmax(-1) == score.argmax(-1)
        gain_np, agree_np, v_np = gain.double().cpu().numpy(), agree.cpu().numpy(), v_imp.cpu().numpy()
        la._delta_stats(stats, co.ml_t, prior, score, None)  # the macro cutoff's readout: the roots whose target moved (no acting row here)
        kinds = co.su["kinds"]
        seq = lambda x: float(np.cumsum(x, dtype=np.float64)[-1]) if len(x) else 0.0  # noqa: E731  (the sums in root order, as a bincount's)
        for code in np.unique(kinds):
            at = kinds == code
            stats[f"kind/{la.kind_names[code]}/roots"] = float(at.sum())
            stats[f"kind/{la.kind_names[code]}/q_gain_sum"] = seq(gain_np[at])
        stats["macro/q_gain_sum"] = seq(gain_np)
        stats["macro/agree_sum"] = float(agree_np.sum())
        for k in [k for k in stats if k.startswith("kind/") and k.endswith("/options")]:
            del stats[k]  # reported at the enqueue (``macro/roots`` stays: the roots finalized here, the ratios' denominator)
        self._add_stats(stats)
        age = self.call_no - co.call
        macro = info["macro"]
        batch = AsyncBatch(t=co.t, envs=envs, envs_t=co.su["envs_t"], score=score, v_improved=v_imp, macro=macro, valued=valued, age=age,
                           q_m=q_m, legal=legal_m)
        q_k, expand, worlds, expanded = macro["q_k"], macro["expand"], macro.get("worlds"), macro.get("expanded")
        W = int(q_k.shape[1])
        for i in range(len(envs)):
            self.done.append(AsyncRoot(t=co.t, env=int(envs[i]), score=score[i], v_improved=float(v_np[i]), q_k=q_k[i], expand=expand[i],
                                       worlds=W if worlds is None else int(worlds[i]), expanded=False if expanded is None else bool(expanded[i]),
                                       batch=batch, row=i))
        self._fin += len(envs)
        self._age_sum += age * len(envs)
        self._age_max = max(self._age_max, age)
        del self.cohorts[co.cid]
        self._host_s += time.perf_counter() - t0


def _run(gen):
    """A generator run to its end: its return value."""
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


def _interleave(gens: list, times: list[float] | None = None, alone: list[float] | None = None):
    """Runs generators in turns, each up to its next yield (a launched leaf pass), and yields once
    per round; returns their return values. The pool's calls of one run while the GPU evaluates
    another's leaves (each waits for its own leaves alone: `Lookahead._actions`). ``times``: each
    generator's seconds in its turns are added there, and to ``alone`` those of the rounds in
    which it was the only one left."""
    out = [None] * len(gens)
    live = list(range(len(gens)))
    while live:
        solo = len(live) == 1
        for i in list(live):
            t0 = time.perf_counter()
            try:
                next(gens[i])
            except StopIteration as stop:
                out[i] = stop.value
                live.remove(i)
            if times is not None:
                dt = time.perf_counter() - t0
                times[i] += dt
                if solo:
                    alone[i] += dt
        if live:
            yield
    return out


def _nan_sd(vals: torch.Tensor) -> torch.Tensor:
    """The unbiased standard deviation of each row of ``vals`` ``[P, w]`` over its entries that are not NaN (the worlds with a
    value under ``macro_w_net``), 0 where a row has fewer than two: ``std(1)`` of a row without a NaN, up to rounding."""
    ok = ~vals.isnan()
    n = ok.sum(1)
    zero = torch.zeros_like(vals)
    mean = torch.where(ok, vals, zero).sum(1) / n.clamp_min(1)
    ss = torch.where(ok, (vals - mean[:, None]) ** 2, zero).sum(1)
    return torch.where(n >= 2, (ss / (n - 1).clamp_min(1)).sqrt(), torch.zeros_like(ss))


def _line_counts(counts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`Lookahead._macro_line_counts` as (plies in fights, fights played into, in a fight at the close); a
    two-tuple (a test's synthetic line follower: plies, fights) stands in a fight nowhere."""
    if len(counts) == 2:
        return counts[0], counts[1], np.zeros(len(counts[0]), dtype=bool)
    return counts[0], counts[1], counts[2]


def _map_choice(actions: np.ndarray) -> np.ndarray:
    """Which actions are CHOOSE_OPTION actions (the action layout's option rows): at a map selection screen, the map
    choices (the travel to a node), the screen's only actions beside the potion verbs."""
    a = np.asarray(actions)
    return (a >= layout.CHOOSE_OPTION_BASE) & (a < layout.CONFIRM)


def _line_ends(outcome: np.ndarray, heart: np.ndarray, w: dict, lines: np.ndarray, rs: np.ndarray) -> None:
    """The waypoint log's line ends (module docs "The waypoint log"; both walkers), in place: for the rows of wave ``w``
    that closed their line (``rs``; ``lines`` each row's line) where the step ended the episode, the env's outcome code and
    whether the Heart was killed there (``ep_stats.heart_killed``: `_expand`'s ``heart``); a close that leaves the episode
    going keeps -1 and False."""
    c = np.flatnonzero((np.asarray(rs) != OPEN) & w["done"] & ~w["err"])
    if len(c):
        outcome[lines[c]] = w["outcome"][c]
        heart[lines[c]] = w["heart"][c]


def _wp_log_table(recs: list[dict]) -> dict[str, np.ndarray]:
    """The waypoint log's records of a line set (`Lookahead._wp_log_note`'s, each with its ``w``) as one table: `WP_LOG_FIELDS`'
    columns, ordered by line, then node (the order of both walkers, whatever their waves)."""
    out = {f: (np.concatenate([r[f] for r in recs]) if recs else np.zeros(0)).astype(dt, copy=False) for f, dt in WP_LOG_FIELDS}
    order = np.lexsort((out["node"], out["line"]))
    return {f: a[order] for f, a in out.items()}


def _take(x: np.ndarray | None, idx: np.ndarray) -> np.ndarray | None:
    """``x[idx]``, or None for a reward rule without state (``reward="events"``)."""
    return None if x is None else x[idx]


def _line(mod):
    """``mod``'s context for a search line's pass (`TransformerAgent.gauntlet_line`), or a no-op without one (the MLP)."""
    fn = getattr(mod, "gauntlet_line", None)
    return fn() if fn is not None else contextlib.nullcontext()


def search_policy(agent, tables: list[str], device, mode: str = "lookahead", pin: bool | None = None, **kw):
    """An evaluation policy (``eval.run_episodes``'s contract, plus ``bind(env, ring)``, which
    the runner calls after its reset, and ``search_stats()``, the search's diagnostics since the
    last bind: per call, as ``ppo.py`` logs them, with ``calls``): ``lookahead`` acts by the argmax
    of the acting scores, ``lookahead_sampled`` samples them (`Lookahead.last_act_score`: the improved
    scores, but at the macro roots under ``macro_act_temp`` their acting rows, so ``lookahead_sampled``
    is the training's behaviour policy; module docs "The rollout leaf, the ply accounting and the prior
    temperature"), and ``last_entropy`` is the acting distribution's. ``kw`` are `Lookahead`'s keyword
    arguments. The policy takes an optional ``skip`` (``act(ring, slot, skip=mask)``, which its
    ``takes_skip`` attribute advertises): `Lookahead.improve`'s skip mask, the rows acting by the
    policy alone (``eval.py --search-skip-finished``). ``last_call()`` gives the bound `Lookahead` and the last
    call's masked logits and target scores (``improve``'s return): what `critic_rows`' search trace reads;
    ``last_values()`` the last call's routed values of the roots' pass (`critic_rows --root-values routed`). ``pin``
    (`Lookahead`'s: the waves' tables in pinned host memory, their passes launched without waiting and read behind an event,
    as the trainer runs the search; None, the default: on a CUDA device, the same values either way): until 2026-11-11 play
    time ran without it, each wave waiting for its pass in blocking copies (notes/research.ideas.md "The round's wall time")."""
    from sts_env import rollout

    from .models import sample

    if mode not in ("lookahead", "lookahead_sampled"):
        raise ValueError(f"mode must be lookahead or lookahead_sampled, not {mode!r}")
    if mode == "lookahead_sampled" and kw.get("macro_staged") is not None:
        raise ValueError("macro_staged acts by a rule (greedy unless a switch is confirmed: module docs \"The staged macro "
                         "search\"): mode lookahead, not lookahead_sampled")
    names = list(dict.fromkeys(list(tables) + ["mask"]))
    state: dict = {"acc": {}, "calls": 0}

    pinned = torch.device(device).type == "cuda" if pin is None else bool(pin)

    def bind(env, ring) -> None:
        la = Lookahead(env, agent, tables, device, pin=pinned, **kw)
        la.reset(ring["monsters"][0])
        state.update(la=la, acc={}, calls=0)

    def search_stats() -> dict[str, float]:
        calls = state["calls"]
        out = {k: (v if k.endswith("_max") else v / max(calls, 1)) for k, v in state["acc"].items()}
        return {**finish_stats(out), "calls": float(calls)}

    @torch.no_grad()
    def observe(ring: dict, slot: int) -> None:
        """The search's trackers at the rows of ``slot`` (every call's first step; alone, a play journal's replayed step:
        the trackers are then where the recorded play had them, with no pass of the policy and no search)."""
        la: Lookahead = state["la"]
        # The transition into `slot` advances the reward state (a no-op right after a reset), and
        # the combat exit term's pre-fight snapshots (`combat_exit.ExitSnapshots.observe`; idempotent).
        la.advance(ring["events"][slot], rollout.done(ring)[slot], ring["monsters"][slot], ring["ep_stats"][slot])
        if la.exit_snap is not None:
            la.exit_snap.observe(ring, slot, rollout.done(ring)[slot])
        if la.charges is not None:  # the combat charges' fights and price tables (`combat_charges.CombatCharges.observe`)
            la.charges.observe(ring, slot, rollout.done(ring)[slot])

    def staged_totals() -> dict | None:
        """The staged macro search's counts since the last bind (`Staged.totals` of the statistics' sums; None without
        ``macro_staged``): what the play's summary holds. A resumed play's are the whole play's (the sums are journaled)."""
        la = state.get("la")
        return Staged.totals(state["acc"]) if la is not None and la.staged is not None else None

    def progress() -> str:
        """The policy's own part of a play's progress line (`eval.play_decisions`): the staged macro search's counts so
        far (`Staged.progress`), empty without it."""
        t = staged_totals()
        return "" if t is None else Staged.progress(t)

    def journal_state() -> dict:
        """What the policy carries from call to call besides its trackers, as JSON holds it (a play journal's record of a
        call): the search's random streams (`Lookahead.rng_state`) and the statistics' sums and call count."""
        return {"rng": state["la"].rng_state(), "acc": dict(state["acc"]), "calls": state["calls"]}

    def set_journal_state(s: dict) -> None:
        """`journal_state`'s dict set back (a resume, after its last replayed step)."""
        state["la"].set_rng_state(s["rng"])
        state.update(acc=dict(s["acc"]), calls=int(s["calls"]))

    @torch.no_grad()
    def act(ring: dict, slot: int, skip: np.ndarray | None = None) -> np.ndarray:
        la: Lookahead = state["la"]
        observe(ring, slot)
        obs = {k: torch.from_numpy(ring[k][slot]).to(device, non_blocking=True) for k in names}
        logits, v = agent(obs)
        ml = masked_logits(logits, obs["mask"])
        if skip is None:
            target = la.improve(ring, slot, ml, v.float())
        else:
            target = la.improve(ring, slot, ml, v.float(), skip=skip)
        state["ml"], state["target"], state["v"] = ml, target, v
        score = la.last_act_score  # the scores the policy acts by: the improved scores unless the acting temperature is set
        accumulate(state["acc"], la.last)
        state["calls"] += 1
        a = score.argmax(-1) if mode == "lookahead" else sample(score)
        p = torch.softmax(score, -1)
        act.last_entropy = -(p * torch.log(p.clamp_min(1e-12))).masked_fill(obs["mask"] == 0, 0.0).sum(-1).cpu().numpy()  # type: ignore[attr-defined]
        return a.to(torch.int32).cpu().numpy()

    act.bind = bind  # type: ignore[attr-defined]
    act.search_stats = search_stats  # type: ignore[attr-defined]
    act.takes_skip = True  # type: ignore[attr-defined]
    act.last_call = lambda: (state["la"], state["ml"], state["target"])  # type: ignore[attr-defined]
    act.last_values = lambda: state["v"]  # type: ignore[attr-defined]  (the last call's routed root pass's values ``[N]``)
    # A play journal's hooks (`sts_train.play_journal`; `critic_rows.critics_step`): the trackers alone at a replayed step,
    # and the state a resume sets after the last one.
    act.observe = observe  # type: ignore[attr-defined]
    # The staged macro search's counts (module docs "The staged macro search"): the summary's and the progress line's.
    act.staged_totals = staged_totals  # type: ignore[attr-defined]
    act.progress = progress  # type: ignore[attr-defined]
    act.journal_state = journal_state  # type: ignore[attr-defined]
    act.set_journal_state = set_journal_state  # type: ignore[attr-defined]
    return act


def target_entropy_max(mask: torch.Tensor) -> torch.Tensor:
    """``log`` of the legal count per row: the entropy of a uniform target (a reference)."""
    return torch.log((mask != 0).sum(-1).clamp_min(1).float())


__all__ = [
    "AsyncBatch", "AsyncRoot", "MacroAsync",
    "COMBAT_KINDS", "EXPAND_RULES", "EXPAND_SES", "MACRO_KINDS", "NEVER_SEARCHED", "NEVER_SEARCHED_WHY", "Lookahead", "accumulate",
    "combat_k_expand", "combat_k_fire", "combat_k_stats", "finish_stats", "kind_names", "parse_kinds", "searchable",
    "format_macro_k_kinds", "improved_value", "macro_world_seeds", "parse_macro_k_kinds", "search_policy", "target_entropy_max",
    "STAGED_COUNTS", "STAGED_DEFAULTS", "STAGED_STATUS", "Staged", "parse_staged",
    "math",
]
