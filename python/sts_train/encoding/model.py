"""The combat policy of the encoding spec (docs/encoding/encoding.pdf): token encoder, transformer
trunk with the relation bias, and the two heads.

    obs tables --Featurizer--> token bags --TokenEncoder--> tokens [B, L, d]
               --Trunk--> outputs --heads--> logits over the legal actions, value

- `Tables` holds every learned table of spec §8 under its spec name and assembles them into the
  one weight matrix the bags index (`inventory.RowSpace`): categorical rows, flag rows, and for
  each number key the rows ``N_k(v)`` of every integer ``v`` in its knot range, computed from the
  key's knot table (or, for the shared number line, from the class's code table and the key's
  projection) on every forward pass. That is the spec's piecewise-linear encoder evaluated at
  the integers, which is all the observation holds; the two fractions go through the formula.
  Draft 11's ROOM token adds its four bags (`TokenEncoder`, ``room_bags``): per bag kind a learned
  bias-free ``d x d`` map of ``sum_i p_i E[id_i]``, ``E`` that same matrix's rows (`Featurizer._bags`;
  an encounter's embedding is ``E_encounter[id]`` plus its expected monsters' ``E_monster`` rows,
  a table of the encounters built once per pass, `Featurizer._encounters`): one ``embedding_bag``
  with per-sample weights per bag, the other bags' entries skipped as padding. Draft 15 (``route``)
  adds the root's map in the same idiom (`TokenEncoder`, ``room_root``): at a ROOM token whose
  ``paths`` row 0 is the root (before an act's first map click) the sum of P(root)'s rows goes
  through a learned bias-free ``d x d`` map of its own; at a node the bag is empty and adds nothing.
- `Trunk` is pre-norm transformer blocks over the padded set, no positional encoding; every
  head of every layer adds ``beta_same`` between two tokens of one creature, ``beta_src``
  between an action and its source row and ``beta_sib`` between two actions of one source row
  (spec §2.5), and a final LayerNorm.
- `TransformerAgent.forward(obs)` returns ``(logits [B, 256], value [B])`` like `MlpAgent`:
  the logit of a legal action's token sits at its action index, so sampling, the env and the PPO
  update all speak in action indices, and identical actions get identical logits. With
  ``value_heads="kind"`` the value MLP's last layer has one output per decision kind
  (`VALUE_HEADS`), and the sample's ``scalars.decision_kind`` picks its head (notes/archive/m3.review.md
  item 5); ``"shared"`` is the one head of before. With ``policy_heads="kind3"`` the policy head
  has one ``W_pi`` per group of decisions (`POLICY_GROUPS`; `TransformerAgent.groups`): every
  decision in combat (``scalars.turn > 0``, whatever its kind), the reward screens out of combat,
  and every other decision out of combat (`OUT_OF_COMBAT_GROUP`); ``"shared"`` is the one matrix
  of before.
- **Stacks** (``stacks``; docs/research/2026-10-09-two-stacks-design.md section 4, the API every
  stack mode provides; the trainer's ``--stacks``): ``"one"`` is the model above, exactly (one
  critic ``v``, the state dict unchanged). ``"shared"`` keeps the one trunk and the one policy head
  and adds a second critic ``w`` shaped as ``v`` (state-dict prefix ``w.``; one output per kind too
  under ``value_heads="kind"``): the macro stack's W beside the combat stack's V, over the same
  trunk output, so no mode runs a second trunk pass. ``agent(obs)`` is the **routed** pass: its
  value is ``v``'s at rows in combat (``scalars.turn > 0``: the env writes the turn while the room
  is in COMBAT, 0 elsewhere) and ``w``'s at rows out of combat. ``agent(obs, stack="macro")`` gives
  ``w``'s output at every row, ``agent(obs, stack="combat")`` ``v``'s (`route`); under ``"one"``
  any ``stack`` but None is refused (`check_stack`). The kwarg works alike in the padded layout,
  the jagged layout (`forward_jagged`), through `compile_trunk` and through the graphed passes
  (`graphs.StaticRunner`: ``runner(obs, stack)``, ``runner.from_host(host, rows, stack)``): the
  compiled jagged function and the CUDA graphs compute ``(logits, V, W)`` and the wrapper routes
  after the replay, so one graph per shape serves every ``stack``. `MlpAgent` has one stack. A
  ``"one"`` checkpoint grows into ``"shared"`` with ``w`` copied from ``v`` (`eval.grow_state`), so
  the grown model's logits and routed values are the checkpoint's bit for bit.
- **Two trunks** (``stacks="two"``; design section 4, track M): two whole stacks over the one
  shared `TokenEncoder`: the **combat stack** keeps the names of before (``trunk.``, ``w_pi.``,
  ``v.``) and the **macro stack** adds a second `Trunk` ``trunk_m.`` (the same d_model, layers and
  heads), its own policy matrix ``w_pi_m.`` (per group too under ``policy_heads="kind3"``) and the
  critic ``w.`` (the name of ``shared``'s macro critic). A row's stack is its class: ``scalars.turn
  > 0`` the combat stack, else the macro stack. The routed pass gives each row its own stack's
  logits and value; ``stack="macro"`` runs every row through the macro stack (a combat row's
  logits are then the macro stack's, which no caller uses: a macro search line closes at a combat
  start), ``stack="combat"`` symmetric. **Routing never runs both trunks on a row:** the batch is
  split by ``turn > 0`` into the two stacks' sub-batches, each runs its own trunk and heads, and
  the outputs are scattered back to row order (`_routed_heads` in the padded layout, over the
  tokens of the whole batch packed once, so a row's trunk input is the tokens the one-trunk model
  would give it; `forward_jagged` in the jagged layout, each sub-batch its own packed sequence;
  `graphs.StaticRunner` pads each sub-batch to its own bucketed shape and replays its stack's
  graph, the captures keyed by (shape, stack)). A ``"one"`` or ``"shared"`` checkpoint grows into
  ``"two"`` with the trunk and the policy matrix copied into both stacks and ``w`` from ``v`` when
  missing (`eval.grow_state`), so the grown model's routed logits and values are the checkpoint's
  (bit for bit in the padded layout: the same tokens through the same kernels, whichever stack).
- **The W tower** (``w_tower`` N > 0, ``stacks="shared"`` alone; the trainer's ``--w-tower N``;
  docs/research/2026-10-21-w-tower-handoff.md): N transformer layers of their own (`WTower`: the trunk's width, heads and
  switches, their own weights and relation betas) over the trunk's outputs at every token, and ``w`` reads the tower's
  output at the VALUE token instead of the trunk's (W's readout gets capacity and attention of its own, which training
  keeps re-fitting as the trunk moves; the policy and ``v`` read the trunk as before). The tower runs only on the rows
  that read W: a routed pass splits the batch by ``scalars.turn`` as ``"two"`` does (`split_routing`: the combat rows
  through the trunk, the policy and ``v``; the macro rows through the same trunk and policy, then the tower and ``w``;
  each sub-batch its own pass, `_routed_heads`, `forward_jagged`, `graphs.StaticRunner` with its graphs keyed by
  stack), ``stack="macro"`` runs it at every row, ``stack="combat"`` never. Each layer's output projections (the
  attention's ``proj``, the MLP's last layer) start at zero, so the tower starts as the identity: a checkpoint without it
  grown into it (``--init-grow``: `eval.grow_state` keeps the tower's initial values) gives W, V and the logits bit for
  bit at ``stack="macro"`` and ``"combat"`` in the padded layout, its routed pass to float reassociation (the split's
  matmul heights). ``w_tower_detach`` (``--w-tower-detach 1``): the tower's input detached, so W's loss no longer
  reaches the trunk (the ablation). 0 (the default): the model of before, bit for bit (no ``w_tower.`` parameters, the
  one routed pass). Refused beside ``--gauntlet`` and ``--xattn`` (unported).
- **The V tower** (``v_tower`` N > 0, ``stacks="shared"`` alone; `vtrunk fit --v-tower N`, ppo's ``--v-tower N``;
  docs/research/2026-11-01-v-tower-handoff.md): the W tower's pattern for the combat critic: N layers of their own (a
  `WTower`, state-dict prefix ``v_tower.``, drawn under a forked RNG with its own seed) over the trunk's outputs at every
  token, and ``v`` reads the tower's output at the VALUE token instead of the trunk's; the policy and ``w`` read as before.
  The tower runs only on the rows that read V: a routed pass splits the batch by ``scalars.turn`` (`split_routing`: the
  combat rows through the trunk, the policy, the V tower and ``v``; the macro rows through the trunk, the policy and ``w``,
  or the W tower and ``w`` where the network has both towers), ``stack="combat"`` runs it at every row, ``stack="macro"``
  never. Born the identity (its output projections zero), so a checkpoint grown into it (`eval.grow_state` keeps the
  tower's initial values) gives V, W and the logits bit for bit at ``stack="combat"`` and ``"macro"`` in the padded layout,
  its routed pass to float reassociation. Its point (the V tower handoff): **V refitted with the trunk frozen** (``vtrunk
  fit --trainable v_tower``: ``v_tower.*`` and ``v.*`` alone), so the policy and W stay the base's to the bit and one
  network plays. The cost is the tower's layers on every combat row the search evaluates. 0 (the default): the model of
  before, bit for bit (no ``v_tower.`` parameters). Refused beside ``--gauntlet``, ``--xattn`` and the option advantage
  head's tower token (``a_tower_value`` 1; unported); the bridge refuses it (`export_numpy.check_stacks`).
- **The W tower's own inputs** (``w_boss`` 1, ``w_map`` 1, two switches, each 0 by default; ``--w-boss`` / ``--w-map`` in
  distill_train and ppo.py; the user's design, 2026-11-04: the map and the act's boss reach W diluted through 8 trunk layers,
  so they are exposed again at the tower's door). `WInputs` (state-dict prefix ``w_tower.inputs.``, so ``--trainable w_head``
  trains them with ``w.`` and ``w_tower.``): what the W tower adds to the trunk's per-token outputs ``T_i`` before its first
  layer, **at existing positions**: no token is appended, so the token layout, the relation biases, the masks and every
  layout's shapes are those of before. ``w_boss``: a W-owned ``nn.Embedding(E_encounter rows, d)`` over
  ``scalars.act_boss_id`` (the encounter coding, draft 7's; id 0, no boss, the zero row and never trained), added to every
  featurizer token of the row (a WhatIf token, appended after the addition, gets none): the tower's input is ``T_i +
  boss(act_boss_id)`` at those positions ``i``. ``w_map``: `WMap`, fresh
  W-owned tables reading the raw ``paths`` columns (draft 11's, never the frozen encoder's embeddings), mirroring the
  encoder's P(r) pseudo-token slot for slot and read by the same `featurizer._Group` rule (clamp to the vocabulary, no row at
  the zero value): ``path.to_boss`` and the 14 counts as own number tables of knot class ``M`` (every integer 0..16, the value
  rows ``ple(v) @ U_k`` as `Tables.weight` makes them), ``path.rest_none`` a flag, ``E_greenkey``, Wing Boots' ``E_flights``
  (as `Featurizer._path` derives it) and ``action.needs_wing``; the ROOM token gets ``T_room + P_w(paths row 0) +
  E_room[symbol] + E_mapy[row]`` (the raw symbol: EMERALD its own row, the same information as the encoder's ELITE plus
  ``room.burning``), each MAP option's CHOOSE_OPTION token ``T_option + P_w(paths row 1 + its option row)`` (plus
  ``needs_wing``; its symbol and row are its own O(r)'s), every other token nothing. A zero row 0 (Neow, an act's start)
  adds nothing, as the encoder's "no current node". **The bags** (the next rooms' distributions) are out of this first cut.
  **Under encoding draft 15** (``--enc ...,route=1``; schema 1.26) P_w(r) gains the 26 route columns as the encoder's P(r)
  does (26 more W-owned number tables of class ``M``), and the root (``paths`` row 0 before an act's first map click, which
  the encoders before read as no node) is read: P_w(root) reaches the ROOM token through a W-owned bias-free ``d x d`` map
  (``w_tower.inputs.map.root``), so W sees the whole act's map at Neow and at an act's first map screen; all zero at birth.
  **Where the positions come from:** nothing new leaves the featurizer: the tower reads each token's ``kind``, ``src`` and
  ``action``, which every layout already carries (`Tokens`; `Bags`' flat arrays and `jagged.pack`'s ``tok`` and ``doc``),
  and the obs's ``paths`` and ``options`` tables, which every pass has (`TransformerAgent.tables`; the graphs' input
  buffers, the search's host batches): a ROOM token is ``kind == ROOM``, a MAP option's action an ACTION token whose source
  is an option row (`OPTION_SRC_BASE`) of kind MAP with a ``paths`` row (the featurizer's own rule for the action's P(r));
  `WMap.prow` names each token's ``paths`` row (-1 none), `WMap.rows_of` every row's vector ``[B, R, d]`` in one
  ``embedding_bag`` (the ROOM's extras folded into row 0, the action's into the rest), and the per-token addition is one
  gather (`WInputs.add_padded`, `add_jagged`). So the inputs flow through **every pass that can read W**: the padded pass
  (`_stack_heads`; the routed split `_routed_heads` and `forward`'s buckets index-select the per-sample inputs ``wx``),
  `forward_jagged` and `compile_trunk`'s whole-pass function (`_jagged` computes them inside, so the graphs
  (`graphs.StaticRunner`, keyed by stack as before, `from_host` included) and `forward_with_w`'s folded W capture them), the
  combo kernels and the fused featurizer (the bags untouched: the inputs come after the trunk), the search's lockstep and
  asynchronous engines and the combat exit term (every one a ``stack="macro"`` or routed pass), eval.py, critic_rows,
  distill_dump and wp_edge. The option advantage head's tower token reads the tower with them too (one function of the
  state at every stack); the V tower never. The additions are computed in float32 outside the amp (the tables are W's
  parameters) and added to the tower's input in its dtype; under ``w_tower_detach`` the trunk's outputs are detached and the
  tables still get their gradient. No host sync, no data-dependent shape (gathers and ``where`` alone). **Born the
  identity:** every table zero, so a checkpoint without them grown into them (``--init-grow 1`` / ``--refit 1 --w-boss 1
  --w-map 1``: `eval.grow_state` keeps the new ``w_tower.inputs.*`` at zero) gives W, V and the logits bit for bit in the
  padded layout and the eager jagged one (exact zeros added), the compiled and graphed passes to their own rounding. 0 and 0
  (the default): the model of before, bit for bit (no ``w_tower.inputs.*`` parameters, no operation; ``w_tower.inputs`` None).
  Needs ``w_tower`` > 0; ``w_boss`` needs ``meta`` (draft 7's ``act_boss_id``), ``w_map`` ``paths`` (draft 11); refused
  beside ``--gauntlet`` and ``--xattn`` (as the tower is) and by ``--model v2``; the bridge refuses them
  (`export_numpy.check_stacks`; notes/communication-mod-notes.md). Recorded in the checkpoint's ``args`` (``w_boss``,
  ``w_map``); ``ppo.py`` carries them as it does ``--w-tower`` (`ARCH_ARGS`, growable from 0 to 1; the kit's
  ``REPRO_W_BOSS`` / ``REPRO_W_MAP``), never removes them.
- **The training-only dropout** (`set_train_dropout`; distill_train's ``--dropout P``, 2026-10-31, the W fit's regularizer
  arms): each `Block` of the trunk and the W tower drops its residual branches' outputs (the attention's after ``proj``,
  the MLP's) at rate P in training mode alone (`Block._dropout`). The rate is a plain attribute of each block (``drop``,
  0 at construction): no parameter, buffer or recorded argument, so no checkpoint carries it, every loaded network has 0,
  and at 0 the block is the block of before (no operation; ``training`` not read; Dynamo guards the read of ``drop``, a
  constant 0 on every inference path, so a compiled pass never recompiles for it).
- **The WhatIf tokens** (``wi`` 1; `distill_train`'s ``--wi 1 --wi-data WI``; docs/research/2026-10-27-whatif-build-brief.md,
  the user's idea: the W tower reads, beside the state, the outcome histograms of the hypothetical fights "encounter e,
  right now, with this deck, relics, HP and potions" the network's own greedy play gave in fresh worlds, one token per
  (encounter, variant) of the row's target set E(y)): a module ``wi`` (state-dict prefix ``wi.``; `WhatIf`: ``proj`` =
  Linear(14, 48) -> GELU -> Linear(48, d), ``type_emb`` = Embedding(8, d), drawn under a forked RNG with its own seed, so
  every other weight draws as the flag-off model's) whose token for slot ``i`` of a row is ``proj([hist(12), variant,
  log2(n) / 6]) + type_emb[etype] + enc_vec[enc]``, ``enc_vec`` the featurizer's encounter coding (`Featurizer._encounters`
  over `TokenEncoder.weight`: the encounter's ``E_encounter`` row plus its expected monsters' ``E_monster`` rows, the
  coding of the ROOM token's bags and of ``scalars.act_boss_id``; ``enc`` = the engine's vocab id + 1, 0 none; frozen with
  the trunk under ``--trainable w_head``). The obs dict carries the slots as ``wi_hist [B, 32, 12]`` (float, the 12-bin
  outcome histogram), ``wi_enc [B, 32]``, ``wi_type [B, 32]`` (0-5 the types a-f, 7 pad), ``wi_var [B, 32]`` (0 literal,
  1 deck-only), ``wi_n [B, 32]`` (the fights behind the histogram; **0 masks the slot**: the pad, a fight with no
  outcome, a dropped type; `WI_KEYS`); absent keys, or ``wi`` 0: no tokens. The tokens enter **the W tower's input
  alone** (never the trunk, the policy or ``v``): in the padded pass (`_stack_heads`, `_wi_extend`) the live slots are
  compacted to the front and trimmed to the batch's largest live count E, their vectors appended after the trunk's
  per-token outputs of the macro rows (``[B, L + E, d]``; a padding slot a zero vector), the relation biases zero for
  them, the key bias -inf where masked, and the tower's output is read at the VALUE position as before (the appended
  positions are dropped). A batch with every slot masked appends nothing: ``wi`` 1 with every token masked gives the W of
  ``wi`` 0 with the same weights bit for bit (a masked row inside a batch with live rows: to float reassociation, the
  attention's key count). The option advantage head's tower token (``a_tower_value``) reads the same extended pass at
  ``stack="macro"``; on the combat stack (no W) the tower runs without them. **The padded layout alone**: the jagged
  passes (`forward_jagged`, `graphs.StaticRunner`, `compile_trunk`'s whole-pass function, `forward_with_w`'s folded W)
  refuse an obs with the keys (NotImplementedError) and run as before without them, so a ``wi`` checkpoint plays in
  eval.py and the search with no tokens (every slot masked: the flag-off model's W). Needs ``w_tower`` > 0 (the tower is
  what reads them) and draft 11's encoding (``paths``: the encounter table); refused beside ``--gauntlet`` and
  ``--xattn``. 0 (the default): the model of before, bit for bit (no ``wi.`` parameters). The bridge refuses it
  (`export_numpy.check_stacks`); ``ppo.py`` refuses ``--wi 1`` and a ``wi`` init (no tokens online).
- **The advantage head** (``a_head`` 1; the trainer's ``--a-head 1``; docs/research/2026-10-22-advantage-head-handoff.md):
  the dueling split Q(y, a) = W(y) + A(y, a) with sum_a pi(a|y) A(y, a) = 0: W carries a state's level, A the contrast
  between its options (how much better or worse each is than the policy's average), fitted to the search's paired
  per-world values (`distill_train`; the handoff's stage 2). ``a_head`` is an MLP (``2d -> d``, GELU, ``-> K``; state-dict
  prefix ``a_head.``) over each action token's trunk output concatenated with its sample's VALUE output (the trunk's, never
  the W tower's), one output per decision kind as the critics' under ``value_heads="kind"`` (``scalars.decision_kind``
  picks it; one under ``"shared"``; a scalar under ``value_dist`` too: a contrast, not a distribution), scattered to the
  action indices as the logits are: ``A [B, 256]`` float32 (the heads run outside the autocast), the head's output at
  each legal action, 0 elsewhere, uncentered (`models.center_adv` centers it by the policy at use). ``agent(obs,
  adv=True)`` returns ``(logits, value, A)`` in the padded and the jagged layout, through `compile_trunk` and the graphs
  (`graphs.StaticRunner` captures A beside the logits; `from_host`, the search's, does not return it), at every
  ``stack``; ``agent(obs)`` the pair of before; ``adv=True`` without the head is a ValueError. Nothing adds A to the
  logits or the values: with the head a pass's logits and values are the headless model's (bit for bit in the eager
  passes; the compiled pass up to Inductor's fusion). The head is drawn under a forked RNG (every other weight draws as
  the flag-off model's) and its last layer starts at zero: A = 0 at birth, so a checkpoint without it grows into it
  (``--init-grow 1``: `eval.grow_state` keeps the head's initial values) and plays as before. PPO puts no loss on it (its
  parameters get no gradient). The bridge refuses it for now (`export_numpy.check_stacks`, `sts_bridge.net`;
  notes/communication-mod-notes.md); refused beside ``--gauntlet`` and ``--xattn`` (unported). 0 (the default): the
  model of before, bit for bit (no ``a_head.`` parameters, no op). Under ``stacks="two"`` the one head reads both trunks'
  outputs (the combat sub-batch's from ``trunk``, the macro sub-batch's from ``trunk_m``): fine for a fit at the macro roots
  alone; a fit at the combat roots too (``--a-combat 1``) would train one first layer on two feature spaces.
  **The option architecture** (``a_arch="option"``, the trainer's ``--a-arch option``; the user's design, 2026-10-22;
  `OptionAHead`, the module in the MLP's place under the same prefix: ``a_head.kind_emb``, ``a_head.opt_blocks.*``,
  ``a_head.cross_blocks.*``, ``a_head.norm``, ``a_head.alpha``): each legal action ``a``'s ``h[a]`` (its ACTION token's
  trunk output after the final LayerNorm, plus ``kind_emb[kind]``) runs through ``a_opt_depth`` `Block`s (the trunk's
  switches, no sibling bias, weights shared by the options) over its own set: slot 0 ``h[a]``, the action's own OPTION
  row (the OPTION token whose ``src`` is the action's: its source row; masked where it has none), with the W tower and
  ``a_tower_value`` 1 (the default there) the tower's output at the VALUE token (detached: A never trains the tower, nor
  the trunk through it, as the MLP head never reads the tower), and the sample's state tokens (GLOBAL,
  VALUE, PLAYER, MONSTER, CARD, POWER, RELIC, POTION, MAPNODE, ROOM; never an ACTION token, never another option's row),
  with the relation biases of spec §2.5 (``same`` between tokens of one creature, ``src`` between slot 0 and the action's
  source rows, no siblings) and the padding masked: ``g[a]`` the output at slot 0. Then ``a_cross_depth`` blocks over the
  sample's ``g`` set (no relations, padded to the batch's largest legal count), a LayerNorm, and ``A(a) = alpha[kind] .
  G[a]``, ``alpha [K, d]`` zero at birth (A = 0) as ``kind_emb`` (K the kinds under ``value_heads="kind"``, else 1; the
  blocks drawn as `Trunk`'s, `init_blocks`). The cost is a trunk-sized pass per option, so it runs only when ``adv=True``
  asks for A and only in the padded eager pass: the pair call computes nothing more in any layout (the graphs and the
  compiled pass hold no A), and ``adv=True`` in the jagged layout (`forward_jagged`, `graphs.StaticRunner`) raises
  NotImplementedError. ``agent(obs, adv=True, adv_rows=M)`` (M bool ``[B]``) computes A at the rows of M alone (0 at
  the others; the W tower's extra pass for the token on those rows alone, without gradients): eval.py's advantage modes
  and critic_rows pass the ``--adv-kinds`` rows they score, so the combat rows cost nothing (the MLP head ignores the
  mask). The batch's (sample, action) pairs run flattened, sorted by their sample's state count, in chunks
  of at most `OPTION_CHUNK_TOKENS` set tokens (each chunk recomputed in the backward pass: one chunk's activations at a
  time), the last per-option block computing slot 0 alone (`Block.forward_first`). The tower token runs the W tower on
  the combat stack's rows too, so A is one function of the state at every ``stack``.
  **The head's own training pass** (the trainer's ``--a-train 1``, `ppo` module docs "The advantage heads in training";
  docs/research/2026-10-23-advantage-training-handoff.md): ``with agent.a_only(): logits, value, A = agent(obs, adv=True)``
  takes the padded path through the eager trunk and tower whatever the layout (`eager_padded`: no graph, no compiled twin)
  and runs everything but the head under ``torch.no_grad()``, so the head reads the trunk's outputs and the tower's VALUE
  output as leaves: a loss on ``A`` reaches ``a_head.*`` alone, and the trunk's, tower's, policy's and critics' gradients stay
  None (tests/test_a_train.py). The logits and values come back without gradients. `eager_padded` alone serves the option
  head's play-time callers on a jagged-layout agent (the trainer's in-run advantage modes): the jagged ``adv=True`` call
  still raises, the context chooses the padded eager pass explicitly.
- **The HL-Gauss value head** (``value_dist``, a `valuedist.ValueDist`; the trainer's ``--value-dist hlgauss``;
  docs/research/2026-10-18-hl-gauss-design.md): each critic's last layer gives M logits per output (``K x M`` under
  ``value_heads="kind"``; it starts at zero: a fresh head's value is its range's middle) and `_critic` returns their expectation over the critic's bin centres (non-persistent buffers
  ``value_edges``, ``value_centres``, ``value_sigma``: row 0 ``v``'s, row 1 ``w``'s), so every pass, graph and caller
  reads a scalar value as before. Inside `value_logits` (the learner's passes) the critics return the logits ``[B, M]``
  instead and the routing carries the extra dimension. None (the default): the scalar head of before, bit for bit.
  **Per critic** (``value_dist.critics``; the trainer's ``--value-dist-critics``, ``distill_train``'s refit): under ``v``
  or ``w`` only that critic has M outputs per head, the zero start and the expectation; the other keeps the scalar
  head's width, draw and output, bit for bit the scalar model's critic (`_critic`). Inside `value_logits` the scalar
  critic returns its number at every one of the M columns (a broadcast view), so the routed value, the sub-batch
  scatters (`_routed_heads`, `graphs.StaticRunner._split`) and `forward_with_w`'s W keep one width ``[., M]``; a loss
  reads column 0 at that critic's rows. The supports' buffers keep both rows. ``critics="w"`` under ``stacks="one"`` is
  refused (no ``w``).
- **The leaf passes' kernels** (`use_kernels`; the trainer's ``--attn-kernel``, ``--amp-encoder``, ``--fused-gelu``;
  docs/research/2026-10-24-leaf-pass-kernels-brief.md, notes/design.md "The leaf passes' kernels"): three settings of the
  compiled jagged layout's inference passes, each off by default (the kernels of before, bit for bit) and none touching a
  pass with gradients, the padded layout or the bridge. ``attn="flex_tuned"``: `jagged.attend`'s tuned FlexAttention (one
  packed int32 of relations per token, a 16-token block mask, the tiles measured on a B200): the same bias and sums,
  another accumulation order. ``amp_encoder`` (1 or 2): under the leaf passes' amp (`amp`), with gradients off. 1: the
  token encoder's per-type mixers, the fractions' rows and the ROOM bags' maps run under a bfloat16 autocast
  (`TokenEncoder.embed`: their GEMMs on tensor cores, the LayerNorms in float32); the bags, the tokens and the trunk's
  residual stream stay float32 as before. 2: the tokens enter the trunk in bfloat16 too (`_jagged`), so its residual
  stream and its LayerNorms' reads are bfloat16 (the statistics float32; the final LayerNorm writes float32). The float32
  roots' pass and every pass with gradients keep the float32 encoder. ``fused_gelu``: under amp each block's first MLP
  GEMM carries GELU in its cuBLASLt epilogue (`Block._mlp`, `fused_gelu_linear`: cuBLASLt's tanh GELU on the float32
  accumulator, rounded to bfloat16 once where the plain path rounds the GEMM's output and then the GELU's: about one
  bfloat16 ULP apart, beside the approximation's ~1e-3). The trunks and the tower hold ``attn`` and ``fused_gelu``, the
  agent ``amp_encoder``; a change drops the runner's graphs.
  ``combo_kernels`` (the trainer's ``--combo-kernels``; docs/research/2026-10-24-fused-featurizer-brief.md): the compiled
  jagged passes without gradients run `_combo_pass`, `_jagged` compiled with Inductor's horizontal fusion (``combo_kernels``:
  the scheduler's independent kernels launched as one, about half a pass's launches) from its own copy of the code object
  (its own Dynamo cache and recompile budget); each sub-kernel runs the plain compile's kernel's code, but a group of
  merged reductions (the LayerNorms) takes one launch configuration from its largest member, so the pass equals the plain
  compile's as measured (tools/speed/combo_parity.py: an RTX 5090 and a B200, torch 2.13.0), not by construction.
  ``fused_featurizer`` (``--fused-featurizer``): in those passes (on CUDA) every token type's bags are summed by a Triton
  kernel (`bags.bags_all`, a launch per type: the slots in order from zero, a padding slot's load skipped; the bag kernel's
  sums bit for bit) instead of an extern embedding_bag kernel per type, which loads every padding slot's row; the ROOM bags'
  entries (per-entry weights) keep embedding_bag. The fused featurizer alone is bit for bit against the passes of before
  (by construction), the combo kernels alone as measured; together they are not (the combo kernels' partition follows the
  graph: float noise, notes/design.md "The leaf pass in fewer kernels"). The agent holds ``combo_kernels``, the token
  encoder ``fused_bags``.
  ``block`` (the trainer's ``--block-kernel {torch,attn,fused}``; `BLOCK_KERNELS`; docs/research/2026-11-07-fused-leaf-pass-design.md
  and the kernel modules `fused_attn`, `fused_mlp`): the blocks' kernels in the jagged inference passes on CUDA under the leaf
  passes' bfloat16 autocast (`kernels_in_use`: a pass with gradients, a float32 pass or a CPU agent runs the blocks of before
  whatever the setting). "attn": each block's attention is one Triton kernel, `fused_attn.doc_attn` (a program per tile of
  queries and every head; the document mask and the three relation indicators computed once per tile pair from the packed
  attributes, not per head and score; FlexAttention's per-score arithmetic in another tile and head order: float noise), over
  the 16-token block mask and the packed attributes as "flex_tuned" packs them (`mask_block`, `jagged_of`): on the exact passes
  (above the runner's graph batch, whose real token count the runner knows after its one sync) over the documents' query tiles
  (`jagged.doc_tiles` from the packed batch's extents and `forward_jagged`'s ``max_docs``, built once per pass with the packed
  attributes and the key ranges for the trunk and the tower, `attn_inputs`: the kernel's fast walk over a document's own keys), on the
  graphed passes (whose padding varies between replays of one key) over the block ranges (`jagged.kv_range`): the same
  numerics class, the two walks apart in the last bits as any two batch compositions are; the LayerNorms,
  the GEMMs, the residual adds and the MLP are autocast's kernels as before (``fused_gelu`` honoured). "fused": the whole block
  as four Triton kernels (`Block.forward_jagged`): ``ln1`` + ``qkv`` (`fused_mlp.ln_linear`), the attention, ``proj`` + the
  residual (`linear_res`), ``ln2`` + the GELU MLP + the residual (`ln_mlp`: the hidden activation never reaches HBM). The
  roundings are autocast's (the LayerNorm in float32 rounded to bfloat16 before its GEMM, float32 accumulation, each GEMM
  output rounded once to bfloat16, the residual add in float32 stored in the stream's dtype) but for two: the biases are added
  in float32 unrounded, and the GELU is the erf one on the float32 pre-activation rounded once (autocast rounds twice;
  ``fused_gelu``'s cuBLASLt path once with the tanh form); the accumulation orders are the kernels' own. ``attn`` and
  ``fused_gelu`` are unread by the fused blocks. Their GEMM weights go in as bfloat16 copies cached per trunk and tower
  (`FusedWeights`, `fused_refresh`: keyed as `TokenEncoder.weight`'s cache, refreshed in place before a pass and outside the
  compiled function, so the graphs read them where they were captured and an optimizer step or a `load_state_dict` shows on
  the next pass). Both values are numerics flags (the argmax moves at near ties alone: tools/speed/pass_parity.py); "torch"
  (the default) is the blocks of before, bit for bit. Which pays is the card's: "attn" on a B200/xxxxxx, where the fused LayerNorm
  + GEMM kernels lose to cuBLAS (even their TMA forms) and the attention kernel wins; "fused" on an RTX 5090, where the three win
  1.2-1.7x over autocast's kernels (`fused_mlp`'s module docs have the measurements; the module sets Triton's allocator at import,
  for its TMA descriptors' workspace: process-global). Refused (`block_kernel_refusal`): the architecture switches (`ARCH`),
  shapes the kernels do not take (the heads a power of two from 2 to 16, the head dimension from 16 to 128; under "fused" d in
  `fused_mlp.WIDTHS` and the MLP's hidden width on its chunk), an install without Triton, an agent off CUDA. The trunks and the
  towers hold ``block_kernel``; a change drops the runner's graphs.
- **The S tokens** (draft 14, ``EncodingConfig.s``; `featurizer`'s module docs "Draft 14") are the entity/action network's
  (`v2.EntityActionAgent`): `TransformerAgent` refuses the switch (ValueError), since an S token belongs to one action's
  per-action set and v1 has none.
- **The learner's host gaps** (speed track B, `docs/research/2026-10-09-speed-plan.md` section 3;
  the trainer's ``--learn-compile``, ``--learn-fold-x0``; both off by default):
  `compile_featurizer` compiles the featurizer of the exact jagged passes that run eagerly (the
  learner's: its bag deduplication needs the host, so `compile_trunk`'s whole-pass function cannot
  serve it), one compiled function with dynamic shapes whose slot counts are padded to at least 2
  and trimmed after (no recompile per pattern of empty token types); integer work and one float64
  division, so the bags are the eager featurizer's bit for bit (`featurize`). `forward_with_w(obs,
  rows)` is the routed pass plus the macro critic's value at ``rows`` (the trainer's ``x0`` rows,
  their W loss) in one pass: under ``"two"`` in the jagged layout the rows join the macro
  sub-batch (`graphs.StaticRunner`), under ``"shared"`` their W is read from the one pass; the
  padded layout runs today's second ``stack="macro"`` pass. Equal to the second pass up to float
  reassociation (another batch composition).
- **The entity/action network** (``--model v2``; `encoding.v2.EntityActionAgent`, a sibling of `TransformerAgent` over the
  same `Featurizer`, `TokenEncoder` and `Block`; docs/research/2026-10-30-entity-action-arch-design.md): the entity tokens
  alone through a `Trunk` (no ACTION token among them), each action as a query over the entity outputs (`Block.forward_cross`:
  the queries from one tensor, the keys and values from another, the residual stream the queries'), a cross-action stage,
  the logit ``w[kind] . GA``, and two critic stages whose CLS reads the entity outputs and the actions' outputs. Nothing
  here changes for ``--model transformer``: `forward_first` is `forward_cross`'s one-query case, the same arithmetic.
"""

from __future__ import annotations

import contextlib
import functools
import math
import types
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook

from .. import valuedist
from . import bags as fused_bags
from . import fused_attn as FA
from . import fused_mlp as FM
from . import gauntlet as G
from . import inventory, jagged
from . import spec_data as S
from . import xattn as XA
from .featurizer import DRAW_TABLES, PATHS_TABLES, TYPE, Bags, EncodingConfig, Featurizer

ACTIONS = 256
# `value_heads="kind"`: one value output per decision kind of the schema (DESIGN §7.1: kinds 0-15,
# 16 and up reserved), gathered by `scalars.decision_kind`.
VALUE_HEADS = 16
# `policy_heads="kind3"`: one W_pi per group of decisions (the user's idea, 2026-10-08: does one
# matrix shared by combat turns, reward screens, the map, shops and events limit learning?). A
# decision in combat (`scalars.turn > 0`: the env writes the turn while the room is in COMBAT, 0
# everywhere else) is group 0 whatever its kind; out of combat its kind picks its group here. Every
# kind of the schema's `decision_kind` enum must be named (`TransformerAgent` refuses a schema with
# another); a reserved code (16 and up) is group 2.
POLICY_GROUPS = ("combat", "reward", "other")
OUT_OF_COMBAT_GROUP = {
    "TERMINAL": 2,  # no legal action, so no logit
    # The combat kinds: in combat whatever this table says (turn > 0); none is expected out of combat.
    "COMBAT_TURN": 2, "HAND_SELECT": 2, "GRID_SELECT": 2, "CARD_CHOICE": 2,
    "NEOW": 2, "MAP": 2, "EVENT": 2, "MATCH_GAME": 2,
    "COMBAT_REWARD": 1, "CARD_REWARD": 1, "BOSS_RELIC": 1,
    "SHOP": 2, "CAMPFIRE": 2, "DECK_SELECT": 2,
    "CHEST": 1,  # a non-boss chest under Cursed Key (the env opens every other chest itself)
}
# `stacks` (module docs): "one" the model with one critic `v`; "shared" one trunk and policy head,
# two critics `v` (the combat stack's V) and `w` (the macro stack's W), routed by `scalars.turn`;
# "two" two trunks, policy matrices and critics (the combat stack `trunk`, `w_pi`, `v`; the macro
# stack `trunk_m`, `w_pi_m`, `w`) over one token encoder, each row through its own stack.
STACKS = ("one", "shared", "two")
# `forward(obs, stack=...)`: the stack every row takes (its critic under "shared", its trunk, policy
# matrix and critic under "two"); None routes each row by its turn.
STACK_MODES = ("macro", "combat")
# The trunk's architecture switches (`Block`; the distillation bench's variants, docs/research/2026-10-18-distillation-
# bench-design.md) and their defaults, the block of before: a run's arguments name them (`models.build_agent`).
ARCH = {"attn_gate": False, "qk_norm": False, "mlp": "gelu"}
MLPS = ("gelu", "swiglu")
# `TransformerAgent.use_kernels`' ``block`` (the trainer's ``--block-kernel``; module docs "The leaf passes' kernels"): the blocks'
# kernels in the jagged inference passes. "torch": the blocks of before, bit for bit; "attn": the attention as the Triton kernel
# `fused_attn.doc_attn`, the rest as before; "fused": the whole block as the Triton kernels of `fused_mlp` and `fused_attn`
# (`Block.forward_jagged`, `kernels_in_use`).
BLOCK_KERNELS = ("torch", "attn", "fused")
# Dynamo's recompile limit `compile_trunk` makes room for: under a fused block kernel (`use_kernels`' ``block``) the exact and the
# graphed passes are two compiled variants per stack and amp state.
BLOCK_RECOMPILE_LIMIT = 16
FRACTION_KEY = {"PLAYER": "player.hp_frac", "MONSTER": "monster.hp_frac"}
# The observation tables the featurizer reads (the mask decides which ACTION tokens exist); with
# the meta switch (draft 7) the options and the map too, with the paths switch (draft 11) the paths
# and the bags (`TransformerAgent.tables`). Draft 16 (no switch): the orbs, with the combat tables. This list is also
# the row groups' key (`graphs.StaticRunner.names`, `envsizes.row_keys`): two rows that differ in an orb alone are two
# rows only because `orbs` is here.
TABLES = ["scalars", "cards", "cards_b", "hand_dmg", "monsters", "powers", "potions", "relics", "orbs"]
META_TABLES = ["options", "map"]


# Optimizer steps taken in this process (a global step hook): part of the embedding weight cache's
# key (`TokenEncoder.weight`), since a fused optimizer updates parameters without bumping their
# version counters.
_OPTIMIZER_STEPS = [0]


def _count_optimizer_step(optimizer, args, kwargs) -> None:
    _OPTIMIZER_STEPS[0] += 1


register_optimizer_step_post_hook(_count_optimizer_step)


def _pname(key: str) -> str:
    """A parameter name for a spec key (no dot; a signed key's negative table is ``<key>-``)."""
    return key.replace(".", "__").replace("-", "__neg")


def ple(v: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Spec §2.2: ``phi_j(v)`` for ``v [...]`` against ``knots [T + 1]`` -> ``[..., T]``."""
    lo, hi = knots[:-1], knots[1:]
    return ((v[..., None] - lo) / (hi - lo)).clamp(0, 1)


class GroupLinear(nn.Module):
    """``groups`` bias-free ``d x d`` maps (``weight [groups, d, d]``, each initialised as the
    shared ``W_pi``: orthogonal, gain ``gain``); ``forward(x, group)`` gives row ``i`` the map of
    ``group[i]``. Every map runs over every row and `torch.where` keeps the row's own: no shape
    depends on the data (compile, CUDA graphs), and a map equal to a shared matrix computes that
    matrix's `nn.Linear` outputs bit for bit (the same matmul). A map's gradient comes from its own
    rows alone."""

    def __init__(self, d: int, groups: int, gain: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(groups, d, d))
        with torch.no_grad():
            for w in self.weight:
                nn.init.orthogonal_(w, gain)

    def forward(self, x: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight[0])
        for g in range(1, self.weight.shape[0]):
            out = torch.where((group == g)[:, None], F.linear(x, self.weight[g]), out)
        return out


class Tables(nn.Module):
    """The learned tables (spec §8) and their assembly into the bag weight (module docs)."""

    def __init__(self, rows: inventory.RowSpace, d: int, cfg: EncodingConfig):
        super().__init__()
        self.rows, self.d = rows, d
        knots, self.shared = cfg.knots(), cfg.shared()
        self.cat = nn.ParameterDict()
        for name, n in rows.cat.items():
            w = torch.zeros(n, d) if name == "Delta_card" else torch.randn(n, d) * d**-0.5
            self.cat[name] = nn.Parameter(w)
        self.flag = nn.ParameterDict({_pname(n): nn.Parameter(torch.randn(d) * d**-0.5) for n in rows.flag_row})
        self.num = nn.ParameterDict()  # U_k [T, d], or the projection P_k [d, r] of a shared key
        self.code = nn.ParameterDict()  # Z_c [T, r] of a shared class
        self.key_class: dict[str, str] = {}
        for key, cls, signed in inventory.num_keys(cfg.meta, cfg.history, cfg.acts, cfg.final, cfg.paths, bool(cfg.wing), cfg.draw,
                                                   cfg.gold, cfg.s, cfg.route):
            T = len(knots[cls]) - 1
            if not hasattr(self, f"knots_{cls}"):
                self.register_buffer(f"knots_{cls}", torch.tensor(knots[cls], dtype=torch.float32), persistent=False)
                if cls != inventory.FRACTION_CLASS:
                    # phi(v) for every integer v the key's rows stand for (RowSpace: lo < v <= hi).
                    values = torch.arange(S.KNOTS[cls][0] + 1, S.KNOTS[cls][-1] + 1, dtype=torch.float32)
                    self.register_buffer(f"ple_{cls}", ple(values, getattr(self, f"knots_{cls}")), persistent=False)
                if cls in self.shared:
                    self.code[cls] = nn.Parameter(torch.randn(T, self.shared[cls]) * T**-0.5)
            for k in (key, key + "-") if signed else (key,):
                self.key_class[k] = cls
                if cls in self.shared:
                    r = self.shared[cls]
                    self.num[_pname(k)] = nn.Parameter(torch.randn(d, r) * (d * r) ** -0.5)
                else:
                    # A saturated number (every phi_j = 1) has about unit norm.
                    self.num[_pname(k)] = nn.Parameter(torch.randn(T, d) * (d * T) ** -0.5)

    def weight(self) -> torch.Tensor:
        """``[rows.size, d]``: row 0 zero, then the tables in `RowSpace` order."""
        rows = self.rows
        parts = [self.cat[next(iter(rows.cat))].new_zeros(1, self.d)]
        parts += [self.cat[name] for name in rows.cat]
        codes = {cls: getattr(self, f"ple_{cls}") @ z for cls, z in self.code.items()}  # [values, r]
        for key in rows.num:
            cls = self.key_class[key]
            p = self.num[_pname(key)]
            parts.append(codes[cls] @ p.T if cls in self.shared else getattr(self, f"ple_{cls}") @ p)
        parts += [self.flag[_pname(n)][None] for n in rows.flag_row]
        return torch.cat(parts, 0)

    def number(self, key: str, v: torch.Tensor) -> torch.Tensor:
        """``N_k(v)`` by the spec's formula, for any real ``v`` (the fractions; tests)."""
        cls = self.key_class[key]
        if key in self.rows.signed:
            return self._number(key, v.clamp(min=0), cls) + self._number(key + "-", (-v).clamp(min=0), cls)
        return self._number(key, v, cls)

    def _number(self, key: str, v: torch.Tensor, cls: str) -> torch.Tensor:
        p = self.num[_pname(key)]
        phi = ple(v.to(p.dtype), getattr(self, f"knots_{cls}"))
        return (phi @ self.code[cls]) @ p.T if cls in self.shared else phi @ p


@dataclass
class Tokens:
    """A padded batch of tokens: what the trunk and the heads read."""

    x: torch.Tensor  # [B, L, d]
    kind: torch.Tensor  # [B, L] token type, -1 = padding
    creature: torch.Tensor  # [B, L] 0 none, 1 player, 2 + monster row
    src: torch.Tensor  # [B, L] 0 none, else shared by an action and its source row
    action: torch.Tensor  # [B, L] action index, -1 for a state token or padding

    def permuted(self, perm: torch.Tensor) -> "Tokens":
        """The same tokens in another order; ``perm [B, L]`` gives each new position's old one."""
        g = lambda t: t.gather(1, perm)  # noqa: E731
        x = self.x.gather(1, perm[:, :, None].expand_as(self.x))
        return Tokens(x, g(self.kind), g(self.creature), g(self.src), g(self.action))

    def padded(self, extra: int) -> "Tokens":
        """With ``extra`` more padding positions."""
        p = lambda t, v: F.pad(t, (0, extra), value=v)  # noqa: E731
        return Tokens(F.pad(self.x, (0, 0, 0, extra)), p(self.kind, -1), p(self.creature, 0), p(self.src, 0), p(self.action, -1))

    def rows(self, sel: torch.Tensor) -> "Tokens":
        """The samples ``sel [n]`` (long), at the same padded length."""
        g = lambda t: t.index_select(0, sel)  # noqa: E731
        return Tokens(g(self.x), g(self.kind), g(self.creature), g(self.src), g(self.action))


class TokenEncoder(nn.Module):
    """Bags -> token vectors (spec §2.4): ``x = sum of rows``, ``t = x + MLP_type(LayerNorm(x))``."""

    def __init__(self, rows: inventory.RowSpace, d: int, cfg: EncodingConfig, mixer_mult: int = 2):
        super().__init__()
        self.d = d
        self.tables = Tables(rows, d, cfg)
        self.dedup = True
        # `TransformerAgent.use_kernels`' fused_featurizer: in a compiled CUDA pass without gradients each token type's bag
        # by `bags.bags` (a Triton kernel, a launch per type: the bag kernel's sums, bit for bit, without the padding slots'
        # loads) instead of an extern embedding_bag kernel per type (`embed`).
        self.fused_bags = False
        # `weight`'s cache: the tensor, the key it was computed under, the tables' parameters.
        self._w: torch.Tensor | None = None
        self._w_key: tuple | None = None
        self._w_params: list[nn.Parameter] | None = None
        # Static encounter embedding cache (eval mode) and CPU hash multipliers (for CPU->GPU embed).
        self._enc_cache: tuple | None = None
        self._hash_mult_cpu: torch.Tensor | None = None
        g = torch.Generator().manual_seed(0x5EED)
        self.register_buffer("hash_mult", torch.randint(1, 1 << 62, (256,), generator=g) | 1, persistent=False)
        self.mixer = None
        if cfg.mixer:
            self.mixer = nn.ModuleDict()
            for name in cfg.token_types():
                last = nn.Linear(mixer_mult * d, d)
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
                self.mixer[name] = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, mixer_mult * d), nn.GELU(), last)
        # Draft 11: the ROOM token's bag maps, one bias-free d x d map per bag (`spec_data.ROOM_BAGS`;
        # the ROOM type row is the token's bias), made last so the lower drafts' draws are unchanged.
        self.room_bags = nn.ModuleDict({b: nn.Linear(d, d, bias=False) for b in S.ROOM_BAGS}) if cfg.paths else None
        # Draft 15: the root's map, one bias-free d x d map of the sum of P(root)'s rows (the bags' idiom; made after the
        # bag maps, so the lower drafts' draws are unchanged).
        self.room_root = nn.Linear(d, d, bias=False) if cfg.route else None

    def _vectors(self, name: str, idx: torch.Tensor, frac: torch.Tensor | None, w: torch.Tensor,
                 mix: tuple[torch.Tensor, ...] | None = None, encounters: tuple[torch.Tensor, ...] | None = None,
                 x: torch.Tensor | None = None) -> torch.Tensor:
        """A token type's vectors from its bags ``idx`` (``x``: their sums when made already, `embed`'s fused bags)."""
        if x is None:
            x = F.embedding_bag(idx, w, mode="sum", padding_idx=0)
        if frac is not None:
            x = x + self.tables.number(FRACTION_KEY[name], frac)
        if mix is not None:  # draft 11's bags (`Featurizer._bags`): each bag's p-weighted sum, through its map
            ref, p, bag = mix[:3]
            enc = self._encounter_vectors(encounters, w)  # [E, d], row 0 zero
            for k, b in enumerate(S.ROOM_BAGS):
                on = bag == k
                table = enc if S.ROOM_BAG_TABLES[k] == "E_encounter" else w
                v = F.embedding_bag(torch.where(on, ref, 0), table, mode="sum", padding_idx=0,
                                    per_sample_weights=torch.where(on, p, 0.0).to(w.dtype))
                x = x + self.room_bags[b](v)
            if len(mix) > 3:  # draft 15: P(root)'s rows (none at a node: the zero vector), through the root's map
                x = x + self.room_root(F.embedding_bag(mix[3], w, mode="sum", padding_idx=0))
        if self.mixer is not None:
            x = x + self.mixer[name](x)
        return x

    def _encounter_vectors(self, encounters: tuple[torch.Tensor, torch.Tensor], w: torch.Tensor) -> torch.Tensor:
        """``[E, d]``: encounter embeddings, cached across eval passes while `w` and `encounters` are unchanged."""
        rows, ew = encounters
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            key = (self._w_key, w.data_ptr(), w.dtype, w.device, rows.data_ptr(), rows._version, rows.device)
            cached = self._enc_cache
            if cached is not None and cached[0] == key:
                return cached[1]
            rows_d = rows.to(w.device, non_blocking=w.is_cuda) if rows.device != w.device else rows
            ew_d = ew.to(w.device, non_blocking=w.is_cuda) if ew.device != w.device else ew
            enc = F.embedding_bag(rows_d, w, mode="sum", per_sample_weights=ew_d.to(w.dtype))
            self._enc_cache = (key, enc)
            return enc
        return F.embedding_bag(rows, w, mode="sum", per_sample_weights=ew.to(w.dtype))

    def _apply(self, fn, *args, **kwargs):
        self._w = self._w_key = self._w_params = self._enc_cache = self._hash_mult_cpu = None
        return super()._apply(fn, *args, **kwargs)

    def invalidate_weight(self) -> None:
        """Forgets `weight`'s cache (after an edit it cannot see: one through ``.data``)."""
        self._w_key = None
        self._enc_cache = None

    def weight(self) -> torch.Tensor:
        """`Tables.weight`, cached while no gradient is taken: in inference the matrix is the
        same for every call, and its assembly is about 200 small kernels. The cache is keyed on
        every optimizer step in the process (a global step hook: a fused optimizer bumps no
        version counter) and the tables' parameters' storage and version counters (an in-place
        edit, a `load_state_dict`); an edit through ``.data`` needs `invalidate_weight`. A
        refresh writes into the cached tensor's storage (the CUDA graphs of
        `graphs.StaticRunner` read it there). With gradients on it is computed afresh."""
        if torch.is_grad_enabled():
            return self.tables.weight()
        if self._w_params is None:
            self._w_params = list(self.tables.parameters())
        key = (_OPTIMIZER_STEPS[0], *((p.data_ptr(), p._version) for p in self._w_params))
        if key != self._w_key:
            w = self.tables.weight()
            old = self._w
            if (old is not None and old.shape == w.shape and old.dtype == w.dtype and old.device == w.device
                    and old.is_inference() == torch.is_inference_mode_enabled()):
                old.copy_(w)
            else:
                self._w = w
            self._w_key = key
        return self._w

    def embed(self, bags: Bags, w: torch.Tensor | None = None, amp: bool = False) -> torch.Tensor:
        """``[M, d]``: every token's vector, in the bags' flat order. A batch repeats most of its
        tokens (the same Strike in thousands of hands, the same relic in every sample), so each
        distinct bag is embedded once and the result is shared (the packed layout; the static
        layout embeds every slot: `torch.unique` needs the host). ``w``: `weight` by default.
        ``amp`` (`TransformerAgent.use_kernels`' ``amp_encoder``, the leaf passes'): the per-type mixers, the ROOM bags' maps
        and the fractions' rows run under a bfloat16 autocast (their GEMMs on tensor cores instead of float32 SIMT; the
        LayerNorms in float32, as autocast has it), the bags stay float32 (a bfloat16 bag kernel ran no faster, nor a gather
        and sum: notes/design.md "The leaf passes' kernels") and the tokens come out in float32 as before (a bfloat16
        residual stream flipped the argmax at rows far from a tie), so the trunk sees the bfloat16 trunk's own class of
        perturbation (GEMM inputs and weights rounded) and nothing coarser. False: float32 throughout, as before."""
        w = self.weight() if w is None else w
        sums: dict[str, torch.Tensor] = {}
        if self.fused_bags and bags.valid is not None and w.is_cuda and not torch.is_grad_enabled() and torch.compiler.is_compiling():
            # `TransformerAgent.use_kernels`' fused_featurizer: the compiled pass's bags (its static slots), each type's by
            # the Triton kernel (`bags.bags_all`, a launch per type) instead of an embedding_bag kernel per type; the ROOM
            # bags' entries (their weights, `mix`) keep embedding_bag.
            names = [name for name in bags.slices if bags.idx[name].shape[0] > 0]
            if names:
                sums = dict(zip(names, fused_bags.bags_all([bags.idx[name] for name in names], w)))
        out = []
        # Fast CPU->GPU inference path: when `bags` was produced on CPU and weights live on an accelerator,
        # run row deduplication on CPU before H2D so zero CUDA stream syncs occur and only unique token rows
        # cross PCIe. Bit-for-bit identical to GPU `unique_rows`.
        cpu_to_dev = (not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                      and bags.b.device.type == "cpu" and w.device.type != "cpu" and bags.valid is None)
        dev = w.device
        nb = dev.type == "cuda"
        mult_cpu = None
        if cpu_to_dev and self.dedup:
            if self._hash_mult_cpu is None:
                self._hash_mult_cpu = self.hash_mult.detach().cpu()
            mult_cpu = self._hash_mult_cpu
        pre_unique = bags.pre_unique or {}
        uniform = bags.uniform or ()
        encounters = bags.mix.get("ENCOUNTER")
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            for name in bags.slices:
                idx, frac, mix = bags.idx[name], bags.frac.get(name), bags.mix.get(name)
                if idx.shape[0] == 0:
                    out.append(w.new_zeros(0, self.d))
                elif cpu_to_dev:
                    if frac is None and mix is None and self.dedup:
                        if name in pre_unique:
                            u_idx, inv1 = pre_unique[name]
                            rows, inv2 = unique_rows(u_idx, mult_cpu)
                            inverse = inv2.index_select(0, inv1)
                        else:
                            rows, inverse = unique_rows(idx, mult_cpu)
                        out.append(self._vectors(name, rows.to(dev, non_blocking=nb), None, w).index_select(
                            0, inverse.to(dev, non_blocking=nb)))
                    elif frac is not None and mix is None and self.dedup and idx.shape[0] > 1:
                        rows, frac_u, inverse = unique_rows_with_frac(idx, frac, mult_cpu)
                        out.append(self._vectors(name, rows.to(dev, non_blocking=nb),
                                                 frac_u.to(dev, non_blocking=nb), w).index_select(
                            0, inverse.to(dev, non_blocking=nb)))
                    elif mix is not None and name in uniform:
                        m1 = tuple(t[:1].to(dev, non_blocking=nb) for t in mix)
                        v1 = self._vectors(name, idx[:1].to(dev, non_blocking=nb), None, w, m1, encounters)
                        out.append(v1.expand(idx.shape[0], -1))
                    else:
                        idx_d = idx.to(dev, non_blocking=nb)
                        frac_d = None if frac is None else frac.to(dev, non_blocking=nb)
                        mix_d = None if mix is None else tuple(t.to(dev, non_blocking=nb) for t in mix)
                        out.append(self._vectors(name, idx_d, frac_d, w, mix_d, encounters, sums.get(name)))
                elif frac is None and mix is None and self.dedup and bags.valid is None:
                    if name in pre_unique:
                        u_idx, inv1 = pre_unique[name]
                        rows, inv2 = unique_rows(u_idx, self.hash_mult)
                        inverse = inv2.index_select(0, inv1)
                    else:
                        rows, inverse = unique_rows(idx, self.hash_mult)
                    # index_select, not [inverse]: its backward is a plain scatter-add (advanced
                    # indexing's sorts its indices, and was most of the encoder's time).
                    out.append(self._vectors(name, rows, None, w).index_select(0, inverse))
                elif mix is not None and name in uniform:
                    m1 = tuple(t[:1] for t in mix)
                    out.append(self._vectors(name, idx[:1], None, w, m1, encounters).expand(idx.shape[0], -1))
                else:
                    out.append(self._vectors(name, idx, frac, w, mix, encounters, sums.get(name)))
        return torch.cat(out)

    def forward(self, bags: Bags, pad_multiple: int = 1) -> Tokens:
        return pack(self.embed(bags), bags.b, bags.pos, bags.kind, bags.creature, bags.src, bags.action,
                    bags.batch, _round_up(bags.length, pad_multiple))


def unique_rows(idx: torch.Tensor, mult: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The distinct rows of ``idx [M, K]`` and each row's index among them. Rows are compared
    through a 64-bit hash (a one-dimensional sort) and the result is checked against ``idx``; a
    collision falls back to the exact row-wise sort."""
    key = (idx.long() * mult[: idx.shape[1]]).sum(1)
    keys, inverse = torch.unique(key, return_inverse=True)
    member = torch.empty(keys.shape[0], dtype=torch.long, device=idx.device)
    member.scatter_(0, inverse, torch.arange(idx.shape[0], device=idx.device))  # any one row per key
    rows = idx[member]
    if not bool((rows[inverse] == idx).all()):
        rows, inverse = torch.unique(idx, dim=0, return_inverse=True)
    return rows, inverse


def unique_rows_with_frac(
    idx: torch.Tensor, frac: torch.Tensor, mult: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact unique ``(idx[i], frac[i])`` pairs: 64-bit hash combining `idx` and `frac`'s IEEE-754 bits
    (handles both float64 and float32 fractions, e.g. under `mps_float32`), verified against both tensors."""
    if frac.dtype == torch.float64:
        fb = frac.contiguous().view(torch.int64)
    elif frac.dtype == torch.float32:
        fb = frac.contiguous().view(torch.int32).to(torch.int64)
    else:
        fb = frac.to(torch.float64).contiguous().view(torch.int64)
    key = (idx.long() * mult[: idx.shape[1]]).sum(1) + fb * mult[idx.shape[1]]
    keys, inverse = torch.unique(key, return_inverse=True)
    member = torch.empty(keys.shape[0], dtype=torch.long, device=idx.device)
    member.scatter_(0, inverse, torch.arange(idx.shape[0], device=idx.device))
    rows = idx[member]
    frac_u = frac[member]
    fb_u = frac_u.contiguous().view(torch.int64) if frac.dtype == torch.float64 else (
        frac_u.contiguous().view(torch.int32).to(torch.int64) if frac.dtype == torch.float32 else frac_u.to(torch.float64).contiguous().view(torch.int64)
    )
    if not (bool((rows[inverse] == idx).all()) and bool((fb_u[inverse] == fb).all())):
        comb = torch.cat([idx.long(), fb[:, None]], 1)
        u_comb, inverse = torch.unique(comb, dim=0, return_inverse=True)
        rows = u_comb[:, :-1].to(idx.dtype)
        last = u_comb[:, -1].contiguous()
        if frac.dtype == torch.float64:
            frac_u = last.view(torch.float64)
        elif frac.dtype == torch.float32:
            frac_u = last.to(torch.int32).view(torch.float32)
        else:
            frac_u = last.view(torch.float64).to(frac.dtype)
    return rows, frac_u, inverse


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def _starts(sizes: list[int]) -> list[int]:
    """Each part's start when parts of ``sizes`` lie back to back."""
    out, at = [], 0
    for n in sizes:
        out.append(at)
        at += n
    return out


def pack(flat, b, pos, kind, creature, src, action, batch: int, length: int) -> Tokens:
    """Flat tokens (vectors ``flat [M, d]`` of samples ``b`` at positions ``pos``) as a padded
    batch ``[batch, length, d]``."""
    x = flat.new_zeros(batch, length, flat.shape[1])
    x[b, pos] = flat
    grid = lambda fill, v: torch.full((batch, length), fill, dtype=torch.long, device=flat.device).index_put_((b, pos), v)  # noqa: E731
    return Tokens(x, grid(-1, kind), grid(0, creature), grid(0, src), grid(-1, action))


class SwiGLU(nn.Module):
    """The gated MLP ``W_down (Swish(W_gate h) * W_up h)`` (the trunk's ``mlp="swiglu"``; `ARCH`)."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate, self.up, self.down = nn.Linear(d, hidden), nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(h)) * self.up(h))


def swiglu_hidden(d: int, mlp_mult: int = 4) -> int:
    """The SwiGLU hidden width at the GELU MLP's parameters (``3 d h = 2 d (mlp_mult d)``), rounded to a multiple of 32."""
    return max(32, round(2 * mlp_mult * d / 3 / 32) * 32)


class Block(nn.Module):
    """A pre-norm transformer block whose attention adds the relation bias of spec §2.5. The architecture switches
    (`ARCH`; all off: the block of before, its parameters and initial draws unchanged): ``attn_gate`` multiplies the
    attention's output by ``sigmoid(W_g h)`` before ``proj`` (``h`` the block's normalised input; a full ``d x d`` map,
    Qiu et al. 2025, Kimi K3's gated attention); ``qk_norm`` RMS-normalises each head's query and key with a learned
    gain per head dimension before the dot product (the relation biases then add to bounded content logits);
    ``mlp="swiglu"`` makes the MLP a `SwiGLU` of about the GELU MLP's parameters (`swiglu_hidden`)."""

    def __init__(self, d: int, heads: int, mlp_mult: int = 4, siblings: bool = True, attn_gate: bool = False,
                 qk_norm: bool = False, mlp: str = "gelu"):
        super().__init__()
        assert d % heads == 0
        if mlp not in MLPS:
            raise ValueError(f"mlp must be one of {MLPS}, not {mlp!r}")
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        if mlp == "gelu":
            self.mlp = nn.Sequential(nn.Linear(d, mlp_mult * d), nn.GELU(), nn.Linear(mlp_mult * d, d))
        else:
            self.mlp = SwiGLU(d, swiglu_hidden(d, mlp_mult))
        self.beta_same = nn.Parameter(torch.zeros(heads))
        self.beta_src = nn.Parameter(torch.zeros(heads))
        self.beta_sib = nn.Parameter(torch.zeros(heads)) if siblings else None
        self.gate = nn.Linear(d, d) if attn_gate else None
        self.q_gain = nn.Parameter(torch.ones(d // heads)) if qk_norm else None
        self.k_gain = nn.Parameter(torch.ones(d // heads)) if qk_norm else None
        # The training-only residual dropout (`TransformerAgent.set_train_dropout`; distill_train's ``--dropout``): a plain
        # float, never a parameter, a buffer or a recorded argument, so no checkpoint carries it and a loaded network has 0.
        self.drop = 0.0

    def _dropout(self, h: torch.Tensor) -> torch.Tensor:
        """A residual branch's output ``h`` under the training-only dropout: ``h`` itself at ``drop`` 0 (the block of before:
        no operation and ``training`` not read; a compiled pass guards ``drop``'s value, which stays 0 outside distill_train's
        ``--dropout``) or outside training mode; else
        `F.dropout` at rate ``drop`` (inverted: the kept entries scaled by ``1 / (1 - drop)``)."""
        if self.drop and self.training:
            return F.dropout(h, self.drop, True)
        return h

    def linears(self) -> tuple[list[nn.Linear], list[nn.Linear]]:
        """The block's linear layers in `Trunk`'s initialisation order, and the residual branches' output layers among
        them (their weights scaled down)."""
        if isinstance(self.mlp, SwiGLU):
            mlp_in, mlp_out = [self.mlp.gate, self.mlp.up], self.mlp.down
        else:
            mlp_in, mlp_out = [self.mlp[0]], self.mlp[2]
        lins = [self.qkv, self.proj, *mlp_in, mlp_out] + ([self.gate] if self.gate is not None else [])
        return lins, [self.proj, mlp_out]

    def _qk(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_gain is None:
            return q, k
        dh = q.shape[-1]
        return F.rms_norm(q, (dh,)) * self.q_gain.to(q.dtype), F.rms_norm(k, (dh,)) * self.k_gain.to(k.dtype)

    def forward_jagged(self, x: torch.Tensor, j: jagged.Jagged, bm, kernel: str = "flex", fused_gelu: bool = False, block: str = "torch",
                       fw: "FusedWeights | None" = None, kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                       tiles: torch.Tensor | None = None) -> torch.Tensor:
        """`forward` in the jagged layout (`jagged`): ``x [T, d]``, attention inside each sample. ``kernel``: the attention
        kernel (`jagged.KERNELS`; `TransformerAgent.use_kernels`); ``fused_gelu``: the MLP's first GEMM with GELU in its
        epilogue (`_mlp`). ``block``: the block's kernels as the pass runs them (`BLOCK_KERNELS`, resolved by the trunk:
        `kernels_in_use`). "attn": the attention through `fused_attn.doc_attn` over ``kv`` (the key range per 16-token query
        block, `jagged.kv_range`; ``j`` packed at that block with the attributes) and ``tiles`` (the documents' query tiles,
        `fused_attn.doc_tiles`, when the pass has them: `blocks_jagged`), the rest as before (``bm`` unread). "fused":
        the whole block as the Triton kernels of `fused_mlp` and `fused_attn` over ``fw`` (the GEMM weights in bfloat16,
        `fused_refresh`): ``ln1`` + ``qkv`` as `ln_linear`, the attention, ``proj`` + the residual as `linear_res`, ``ln2`` + the
        MLP + the residual as `ln_mlp` (the erf GELU rounded once; ``kernel`` and ``fused_gelu`` unread; under the training-only
        dropout the MLP keeps the torch path, which applies it). All act on inference passes alone: with gradients on, the
        block of before."""
        T, d = x.shape
        H = self.heads
        if block == "fused" and not (self.drop and self.training):
            qkv = FM.ln_linear(x, self.ln1.weight, self.ln1.bias, self.ln1.eps, fw.qkv, self.qkv.bias)
            x = FM.linear_res(x, self._doc_attn(qkv, j, kv, tiles), fw.proj, self.proj.bias)
            return FM.ln_mlp(x, self.ln2.weight, self.ln2.bias, self.ln2.eps, fw.up, self.mlp[0].bias, fw.down, self.mlp[2].bias)
        h = self.ln1(x)
        if block != "torch":
            a = self._doc_attn(self.qkv(h), j, kv, tiles)
        else:
            q, k, v = self.qkv(h).view(1, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
            q, k = self._qk(q, k)
            a = jagged.attend(q, k, v, j, bm, self.beta_same, self.beta_src, self.beta_sib, kernel).transpose(1, 2).reshape(T, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(h))
        x = x + self._dropout(self.proj(a))
        return x + self._dropout(self._mlp(self.ln2(x), fused_gelu))

    def _doc_attn(self, qkv: torch.Tensor, j: jagged.Jagged, kv: tuple[torch.Tensor, torch.Tensor], tiles: torch.Tensor | None) -> torch.Tensor:
        """The fused attention (`fused_attn.doc_attn`) over this block's ``qkv [T, 3 d]`` (bfloat16 under the leaf passes' amp):
        ``[T, d]``, head h at columns ``h Dh:(h + 1) Dh`` as `jagged.attend`'s output comes out reshaped; the relation bias
        rounded to bfloat16 in a bfloat16 pass, as `jagged.attend` rounds it. ``kv``: the key range per 16-token query block
        (`jagged.kv_range` of ``j``, packed at that block with the attributes); ``tiles``: the documents' query tiles
        (`fused_attn.doc_tiles`), or None for the kernel's walk over ``kv``'s block ranges (`blocks_jagged`)."""
        attr = j.attr if j.attr is not None else jagged.pack_attr(j.creature, j.src, j.act)
        return FA.doc_attn(qkv.contiguous(), attr, j.doc, kv[0], kv[1], self.beta_same, self.beta_src, self.beta_sib, self.heads,
                           qkv.dtype == torch.bfloat16, tiles)

    def _mlp(self, h: torch.Tensor, fused_gelu: bool) -> torch.Tensor:
        """The MLP over ``h``; with ``fused_gelu`` (the GELU MLP, gradients off, under autocast: the leaf passes' bfloat16
        trunk, never the float32 roots' pass) its first layer runs as one cuBLASLt GEMM with GELU in the epilogue
        (`fused_gelu_linear`: the standalone GELU kernel over ``[T, 4d]`` saved, one bfloat16 rounding fewer; cuBLASLt's
        GELU is the tanh approximation, within ~1e-3 of `nn.GELU`'s erf) in autocast's dtype. `TransformerAgent.use_kernels`
        turns it on."""
        dev = h.device.type
        if not fused_gelu or torch.is_grad_enabled() or isinstance(self.mlp, SwiGLU) or not torch.is_autocast_enabled(dev):
            return self.mlp(h)
        lin1, lin2 = self.mlp[0], self.mlp[2]
        dt = torch.get_autocast_dtype(dev)
        return lin2(fused_gelu_linear(h.to(dt), lin1.weight.to(dt), lin1.bias.to(dt)))

    def forward(self, x: torch.Tensor, same: torch.Tensor, src: torch.Tensor, sib: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        """``same``, ``src``, ``sib``: ``[B, 1, L, L]`` 0/1 relation indicators; ``key_bias``:
        ``[B, 1, 1, L]``, 0 or -inf at padding."""
        B, L, d = x.shape
        H = self.heads
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, L, 3, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = self._qk(q, k)
        bias = same * self.beta_same.view(1, H, 1, 1) + src * self.beta_src.view(1, H, 1, 1) + key_bias
        if self.beta_sib is not None:
            bias = bias + sib * self.beta_sib.view(1, H, 1, 1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).reshape(B, L, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(h))
        x = x + self._dropout(self.proj(a))
        return x + self._dropout(self.mlp(self.ln2(x)))

    def forward_cross(self, xq: torch.Tensor, xkv: torch.Tensor, same: torch.Tensor, src: torch.Tensor, sib: torch.Tensor | None,
                      key_bias: torch.Tensor) -> torch.Tensor:
        """`forward` with the queries from ``xq [B, Lq, d]`` and the keys and values from ``xkv [B, Lk, d]``: the residual
        stream is the queries' (the output is ``[B, Lq, d]``); the keys' tokens are read and never written. ``same``,
        ``src``: ``[B, 1, Lq, Lk]`` 0/1 indicators (spec §2.5's relations on the rectangle); ``sib`` likewise, or None (no
        sibling term: a block without ``beta_sib`` must get None); ``key_bias``: ``[B, 1, Lq, Lk]`` (a mask per query: 0 or
        -inf) or ``[B, 1, 1, Lk]`` (a key padding mask). The same arithmetic as `forward` (the normalised queries' Q, the
        normalised keys' K and V, the bias summed in the same order, the gate on the queries' normalised input), so with
        ``xkv`` = ``xq`` it is `forward`. The entity/action network's stages (`encoding.v2`) and `forward_first`."""
        B, Lq, d = xq.shape
        H = self.heads
        hq, hk = self.ln1(xq), self.ln1(xkv)
        w, b = self.qkv.weight, self.qkv.bias  # [3d, d]: the queries' rows, then the keys', then the values'
        q = F.linear(hq, w[:d], b[:d]).view(B, Lq, H, d // H).transpose(1, 2)
        k, v = F.linear(hk, w[d:], b[d:]).view(B, xkv.shape[1], 2, H, d // H).permute(2, 0, 3, 1, 4)
        q, k = self._qk(q, k)
        bias = same * self.beta_same.view(1, H, 1, 1) + src * self.beta_src.view(1, H, 1, 1) + key_bias
        if sib is not None:
            if self.beta_sib is None:
                raise ValueError("forward_cross: a sibling indicator for a block without the sibling bias (siblings=False)")
            bias = bias + sib * self.beta_sib.view(1, H, 1, 1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).reshape(B, Lq, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(hq))
        xq = xq + self.proj(a)
        return xq + self.mlp(self.ln2(xq))

    def forward_first(self, x: torch.Tensor, same0: torch.Tensor, src0: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        """`forward`'s output at position 0 alone, ``[B, d]``: every position's keys and values, position 0's query, its
        attention and MLP (the advantage head's last per-option block, `OptionAHead`, reads slot 0 alone). ``same0``,
        ``src0``: row 0 of the indicators, ``[B, 1, 1, L]``; ``key_bias`` ``[B, 1, 1, L]``. No sibling term (a block
        without ``beta_sib``: the per-option sets hold one action). `forward_cross`'s one-query case."""
        if self.beta_sib is not None:
            raise ValueError("forward_first: a block without the sibling bias (siblings=False)")
        return self.forward_cross(x[:, :1], x, same0, src0, None, key_bias)[:, 0]


def init_blocks(blocks, layers: int) -> None:
    """`Trunk`'s initialisation of its blocks' linear layers (each `Block.linears`): truncated normal weights (std 0.02),
    zero biases, the residual branches' output layers scaled by ``(2 layers)^-1/2`` (``layers`` the residual stream's
    depth). The advantage head's option architecture draws its blocks the same way (`OptionAHead`)."""
    scale = (2 * layers) ** -0.5
    for blk in blocks:
        lins, outs = blk.linears()
        for lin in lins:
            nn.init.trunc_normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)
        for lin in outs:  # the residual branches' output layers
            lin.weight.data.mul_(scale)


# The attention kernels that read the packed attributes over the 16-token block mask (`jagged.pack_attr`, `jagged.TUNED_BLOCK`):
# `jagged.KERNELS`' "flex_tuned" and the fused attention, `fused_attn.doc_attn` (named "doc_attn" here: the kernel a pass runs under
# `BLOCK_KERNELS`' "attn" and "fused", `kernels_in_use`).
PACKED_ATTN = ("flex_tuned", "doc_attn")


def mask_block(kernel: str) -> int:
    """The block mask's block for the attention kernel a pass runs (`kernels_in_use`'s; `jagged.pack`'s ``block``): 16 under the
    kernels that read the packed attributes (`PACKED_ATTN`), else `jagged.BLOCK`."""
    return jagged.TUNED_BLOCK if kernel in PACKED_ATTN else jagged.BLOCK


def jagged_of(x, doc, creature, src, act, kv_num, kv_idx, kernel: str, attr: torch.Tensor | None = None) -> jagged.Jagged:
    """The `jagged.Jagged` of a trunk pass's tensors for the attention kernel the pass runs (``kernel``: `kernels_in_use`'s; the
    block mask at `mask_block`'s block), with the packed attributes under the kernels that read them (`PACKED_ATTN`): ``attr``
    when the pass made them already (`TransformerAgent._jagged`, once for the trunk and the tower), else `jagged.pack_attr` once
    for every block."""
    j = jagged.Jagged(x, doc, creature, src, act, kv_num, kv_idx, None, block=mask_block(kernel))
    if kernel in PACKED_ATTN:
        j.attr = jagged.pack_attr(creature, src, act) if attr is None else attr
    return j


def kernels_in_use(mod, x: torch.Tensor, amp: bool | None = None) -> tuple[str, str]:
    """``(block kernel, attention kernel)`` of a jagged pass over ``x`` through ``mod`` (a `Trunk` or a tower; its ``attn`` and
    ``block_kernel`` are `TransformerAgent.use_kernels`'): the fused blocks (``block_kernel`` "attn" or "fused") on CUDA, without
    gradients and under autocast (``amp``: the pass's, `TransformerAgent.amp`; read from the autocast state when None, inside
    the pass), whose attention is "doc_attn" (`fused_attn.doc_attn`); else "torch" with `jagged.kernel_in_use`'s attention.
    `TransformerAgent._jagged` packs the batch for the pair (the trunk's and the tower's settings are one)."""
    if amp is None:
        amp = torch.is_autocast_enabled(x.device.type)
    if mod.block_kernel != "torch" and amp and x.is_cuda and not torch.is_grad_enabled():
        return mod.block_kernel, "doc_attn"
    return "torch", jagged.kernel_in_use(mod.attn)


def attn_inputs(j: jagged.Jagged, kernel: str, max_docs: int | None) -> tuple | None:
    """What the attention kernel ``kernel`` (`kernels_in_use`'s) reads beside the batch, made once per pass for the trunk and
    the tower (`TransformerAgent._jagged`; `blocks_jagged` takes them): ``(attr, kv_lo, kv_hi, tiles)``, the packed attributes
    (`jagged.pack_attr`) under the kernels that read them (`PACKED_ATTN`) and, under the fused attention, the key range per
    16-token query block (`jagged.kv_range`) and, with ``max_docs`` (the batch's documents, the padding tokens counted:
    `TransformerAgent.forward_jagged`), the documents' query tiles (`jagged.doc_tiles` from the batch's extents: the kernel's
    fast walk over a document's own keys; None without the count: the walk over the block ranges, the same numerics class, the
    two apart in the last bits as any two batch compositions are). None under "flex"."""
    if kernel not in PACKED_ATTN:
        return None
    attr = jagged.pack_attr(j.creature, j.src, j.act)
    if kernel != "doc_attn":
        return attr, None, None, None
    lo, hi = jagged.kv_range(j)
    return attr, lo, hi, (jagged.doc_tiles(j, max_docs) if max_docs is not None else None)


def blocks_jagged(mod, x, doc, creature, src, act, kv_num, kv_idx, attn_in: tuple | None = None) -> torch.Tensor:
    """The blocks of ``mod`` (a `Trunk` or a tower) over ``x`` in the jagged layout (the tensors of a `jagged.Jagged`) with the
    kernels the pass runs (`kernels_in_use`): ``attn_in`` the attention kernel's inputs made once for the pass (`attn_inputs`:
    the packed attributes, the fused attention's key ranges and documents' tiles; the name is the kernel's, not the tower's own
    ``inputs`` module, `WInputs`), else made here (a caller without them: the block ranges' walk); under "fused" each block's
    `FusedWeights` (`fused_refresh`, run before the pass)."""
    block, attn = kernels_in_use(mod, x)
    if attn_in is None:
        attn_in = attn_inputs(jagged.Jagged(x, doc, creature, src, act, kv_num, kv_idx, None, block=mask_block(attn)), attn, None)
    attr, lo, hi, tiles = attn_in if attn_in is not None else (None, None, None, None)
    # (the inputs made for this pass's kernel: the packed attributes under the packed kernels alone, the ranges under the fused one)
    assert (attn_in is not None) == (attn in PACKED_ATTN) and (lo is not None) == (attn == "doc_attn"), (attn, attn_in is not None, lo is not None)
    j = jagged_of(x, doc, creature, src, act, kv_num, kv_idx, attn, attr)
    bm = kv = None
    if attn == "doc_attn":
        kv = (lo, hi)
    else:
        bm = jagged.mask(j)
    fws = None
    if block == "fused":
        fws = mod._fw
        if fws is None:
            raise RuntimeError("the fused blocks' bfloat16 weights are made before the pass: fused_refresh (TransformerAgent.jagged_heads)")
    for i, blk in enumerate(mod.blocks):
        x = blk.forward_jagged(x, j, bm, mod.attn, mod.fused_gelu, block, None if fws is None else fws[i], kv, tiles)
    return x


class FusedWeights(NamedTuple):
    """A block's GEMM weights in bfloat16, contiguous, as the fused kernels take them (`fused_refresh`; `Block.forward_jagged`)."""

    qkv: torch.Tensor
    proj: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


def _fused_params(blk: Block) -> tuple[nn.Parameter, ...]:
    return blk.qkv.weight, blk.proj.weight, blk.mlp[0].weight, blk.mlp[2].weight


def fused_refresh(mod) -> bool:
    """``mod._fw`` (``mod`` a `Trunk` or a tower): under ``block_kernel`` "fused" each block's `FusedWeights`, refreshed when a
    weight changed since (keyed as `TokenEncoder.weight`'s cache is: the optimizer steps in the process and each weight's
    storage and version counter, so an in-place edit, a `load_state_dict` or an optimizer step shows on the next pass; an edit
    through ``.data`` does not), written into the cached tensors where they fit (the runner's graphs read them there) and
    reallocated else (the first build, another device, or the inference-mode state changed); None under the other kernels. Runs
    before a pass, outside the compiled function (`TransformerAgent.jagged_heads`, `graphs.StaticRunner._replay`), and never
    with gradients (nothing reads the copies then). Returns whether the tensors were reallocated (the graphs then hold the old
    ones: the runner drops them)."""
    if mod.block_kernel != "fused":
        if mod._fw is not None:  # (assigned only on a change: the module's attributes are read by the compiled passes)
            mod._fw = mod._fw_key = None
        return False
    if torch.is_grad_enabled():
        return False
    params = [p for blk in mod.blocks for p in _fused_params(blk)]
    key = (_OPTIMIZER_STEPS[0], *((p.data_ptr(), p._version) for p in params))
    if key == mod._fw_key:
        return False
    old = [t for fw in mod._fw for t in fw] if mod._fw is not None else []
    inference = torch.is_inference_mode_enabled()
    if len(old) == len(params) and all(t.shape == p.shape and t.device == p.device and t.is_inference() == inference for t, p in zip(old, params)):
        for t, p in zip(old, params):  # in place: the same tensors, the same list (the graphs and the compiled passes' guards)
            t.copy_(p.detach())
        mod._fw_key = key
        return False
    mod._fw = [FusedWeights(*(p.detach().to(torch.bfloat16).contiguous() for p in _fused_params(blk))) for blk in mod.blocks]
    mod._fw_key = key
    return True


def block_kernel_refusal(block: str, agent) -> str | None:
    """Why `TransformerAgent.use_kernels`' ``block`` cannot run on ``agent`` (None when it can; module docs "The leaf passes'
    kernels"): a value off `BLOCK_KERNELS`; the architecture switches the fused blocks do not implement (`ARCH`: the gate, the
    QK norm, SwiGLU); the shapes the kernels take (`fused_attn.doc_attn`: the heads a power of two from 2 to 16 and the head
    dimension one from 16 to 128; `fused_mlp`: d one of its `WIDTHS`, whose 4 d hidden widths sit on its chunk; the kernels'
    own `torch._check`s stay the backstop at the first pass); an install without Triton; an agent off CUDA."""
    if block not in BLOCK_KERNELS:
        return f"block (the blocks' kernels) must be one of {BLOCK_KERNELS}, not {block!r}"
    if block == "torch":
        return None
    arch = agent.arch
    on = [k for k in ("attn_gate", "qk_norm") if arch.get(k)] + ([f"mlp={arch['mlp']!r}"] if arch.get("mlp", "gelu") != "gelu" else [])
    if on:
        return f"block={block!r} runs the plain block's kernels (the pre-norm block with the GELU MLP): this network's arch has {', '.join(on)}"
    blk = agent.trunk.blocks[0]
    d, H = agent.d, blk.heads
    dh = d // H
    if d % H or not (2 <= H <= 16 and H & (H - 1) == 0) or not (16 <= dh <= 128 and dh & (dh - 1) == 0):
        return (f"block={block!r}: the fused attention takes a power of two heads from 2 to 16 and a head dimension from 16 to 128, "
                f"not d {d} x {H} heads")
    if block == "fused" and d not in FM.WIDTHS:  # (the MLP's hidden width is 4 d: on the kernels' chunk for every width here)
        return f"block='fused': the fused LayerNorm + GEMM kernels take d in {FM.WIDTHS}, not {d}"
    if FM.triton is None or FA.triton is None:
        return f"block={block!r} runs Triton kernels: this install has no Triton"
    dev = next(agent.parameters()).device
    if dev.type != "cuda":
        return f"block={block!r} runs Triton kernels on CUDA: the agent is on {dev}"
    return None


def fused_gelu_linear(h: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``gelu(h @ weight.T + bias)`` as one cuBLASLt GEMM with the GELU epilogue (`Block._mlp`), a custom op so the compiled
    pass keeps it whole (Inductor would otherwise decompose `torch._addmm_activation` into the GEMM and a GELU kernel)."""
    return torch.ops.sts_train.addmm_gelu(bias, h, weight)


@torch.library.custom_op("sts_train::addmm_gelu", mutates_args=())
def _addmm_gelu(bias: torch.Tensor, h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch._addmm_activation(bias, h, weight.t(), use_gelu=True)


@_addmm_gelu.register_fake
def _addmm_gelu_fake(bias: torch.Tensor, h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return h.new_empty(h.shape[0], weight.shape[0])


def _padded_blocks(
    blocks: nn.ModuleList, x: torch.Tensor, same: torch.Tensor, src: torch.Tensor, sib: torch.Tensor, key_bias: torch.Tensor
) -> torch.Tensor:
    """Runs `blocks` in padded layout. In eager CUDA inference, builds each block's relation attention bias
    via one fused 2D GEMM (`torch.addmm` over `[R, B*L*L]` into a single reused `[H, B*L*L]` buffer)
    instead of 7 separate `[B, H, L, L]` elementwise kernel allocations per block (~3x faster attention
    on L~100, bit-exact)."""
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.is_cuda and len(blocks) > 0:
        B, L, d = x.shape
        if B > 0 and L > 0:
            H = blocks[0].heads
            dev = x.device
            dt = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else x.dtype
            has_sib = blocks[0].beta_sib is not None
            R_flat = (torch.stack([same.reshape(-1), src.reshape(-1), sib.reshape(-1)], dim=0)
                      if has_sib else torch.stack([same.reshape(-1), src.reshape(-1)], dim=0)).to(dt)
            kb_1 = key_bias.to(dt).expand(B, 1, L, L).reshape(1, B * L * L).contiguous()
            buf = torch.empty((H, B * L * L), dtype=dt, device=dev)
            bias_view = buf.view(H, B, L, L).transpose(0, 1)
            for blk in blocks:
                h = blk.ln1(x)
                q, k, v = blk.qkv(h).view(B, L, 3, H, d // H).permute(2, 0, 3, 1, 4)
                q, k = blk._qk(q, k)
                if q.dtype != buf.dtype:
                    dt = q.dtype
                    R_flat = R_flat.to(dt)
                    kb_1 = kb_1.to(dt)
                    buf = torch.empty((H, B * L * L), dtype=dt, device=dev)
                    bias_view = buf.view(H, B, L, L).transpose(0, 1)
                beta = (torch.stack([blk.beta_same, blk.beta_src, blk.beta_sib], dim=1)
                        if blk.beta_sib is not None else torch.stack([blk.beta_same, blk.beta_src], dim=1)).to(dt)
                torch.addmm(kb_1, beta, R_flat, out=buf)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias_view).transpose(1, 2).reshape(B, L, d)
                if blk.gate is not None:
                    a = a * torch.sigmoid(blk.gate(h))
                x = x + blk._dropout(blk.proj(a))
                x = x + blk._dropout(blk.mlp(blk.ln2(x)))
            return x
    for blk in blocks:
        x = blk(x, same, src, sib, key_bias)
    return x


class Trunk(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, siblings: bool = True, **arch):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, heads, siblings=siblings, **arch) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        init_blocks(self.blocks, layers)
        # The inference kernels (`TransformerAgent.use_kernels`): the attention kernel (`jagged.KERNELS`), the fused GELU, the blocks'
        # kernels (`BLOCK_KERNELS`) and, under "fused", the blocks' bfloat16 GEMM weights with their cache key (`fused_refresh`).
        self.attn = "flex"
        self.fused_gelu = False
        self.block_kernel = "torch"
        self._fw = None
        self._fw_key = None

    def forward(self, x: torch.Tensor, same: torch.Tensor, src: torch.Tensor, sib: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        return self.ln(_padded_blocks(self.blocks, x, same, src, sib, key_bias))

    def invalidate_weight(self) -> None:
        """Forgets the fused blocks' weight copies' key (`fused_refresh` rebuilds them on the next pass): after an edit the key
        cannot see (one through ``.data``), as `TokenEncoder.invalidate_weight` does for the embedding weight (`ema._invalidate`
        calls both)."""
        self._fw_key = None

    def forward_jagged(self, x, doc, creature, src, act, kv_num, kv_idx, attn_in: tuple | None = None) -> torch.Tensor:
        """The trunk in the jagged layout (`jagged`; the tensors of a `jagged.Jagged`; the kernels of `blocks_jagged`, ``attn_in``
        the attention kernel's inputs made once for the pass, `attn_inputs`)."""
        return self.ln(blocks_jagged(self, x, doc, creature, src, act, kv_num, kv_idx, attn_in))


class WTower(nn.Module):
    """The W tower (module docs; ``--w-tower N``; the V tower, ``v_tower``, is one too): ``N`` pre-norm `Block`s of the trunk's width, heads and switches, with
    their own weights and relation betas, over the trunk's outputs. Drawn as `Trunk` draws its blocks, then each block's
    output layers (the attention's ``proj``, the MLP's last) zeroed: every block adds exactly zero at birth, so the tower
    is the identity. No final LayerNorm (the trunk's output it starts from is normalised already; a second one would
    move W at birth)."""

    def __init__(self, d: int, layers: int, heads: int, siblings: bool = True, **arch):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, heads, siblings=siblings, **arch) for _ in range(layers)])
        for blk in self.blocks:
            lins, outs = blk.linears()
            for lin in lins:
                nn.init.trunc_normal_(lin.weight, std=0.02)
                nn.init.zeros_(lin.bias)
            for lin in outs:  # the residual branches' output layers: the identity at birth
                nn.init.zeros_(lin.weight)
        self.attn = "flex"  # the inference kernels, as `Trunk`'s
        self.fused_gelu = False
        self.block_kernel = "torch"
        self._fw = None
        self._fw_key = None
        # The W tower's own inputs (module docs "The W tower's own inputs"; `WInputs`, state-dict prefix ``w_tower.inputs.``), set
        # by `TransformerAgent` under ``w_boss`` / ``w_map``; None: the tower reads the trunk's outputs alone (the V tower always).
        self.inputs = None

    def forward(self, x: torch.Tensor, same: torch.Tensor, src: torch.Tensor, sib: torch.Tensor, key_bias: torch.Tensor) -> torch.Tensor:
        return _padded_blocks(self.blocks, x, same, src, sib, key_bias)

    def invalidate_weight(self) -> None:
        """`Trunk.invalidate_weight`."""
        self._fw_key = None

    def forward_jagged(self, x, doc, creature, src, act, kv_num, kv_idx, attn_in: tuple | None = None) -> torch.Tensor:
        """The tower in the jagged layout (`Trunk.forward_jagged`'s arguments, ``x`` the trunk's outputs; the kernels of
        `blocks_jagged`; ``attn_in`` the attention kernel's inputs, nothing to do with the tower's own ``inputs``, `WInputs`)."""
        return blocks_jagged(self, x, doc, creature, src, act, kv_num, kv_idx, attn_in)


class _WRows:
    """The W-owned map tables' row space (`WMap`): `inventory.RowSpace`'s attributes (``cat``, ``cat_base``, ``num``,
    ``flag_row``, ``size``; row 0 the zero vector, the categorical tables first, then the number keys' value rows, then the
    flags) over the tables, keys and flags named, each sized as the encoder's (``rows``: the featurizer's `RowSpace`), so
    `featurizer._Group` reads a value into a row of this space exactly as it reads it into the encoder's."""

    def __init__(self, rows: inventory.RowSpace, cats: list[str], keys: list[str], flags: list[str]):
        n = 1
        self.cat: dict[str, int] = {}
        self.cat_base: dict[str, int] = {}
        for t in cats:
            self.cat[t], self.cat_base[t] = rows.cat[t], n
            n += rows.cat[t]
        self.num: dict[str, inventory.NumRows] = {}
        for k in keys:
            nr = rows.num[k]
            self.num[k] = inventory.NumRows(k, nr.cls, n, nr.lo, nr.hi)
            n += nr.hi - nr.lo
        self.flag_row: dict[str, int] = {}
        for f in flags:
            self.flag_row[f] = n
            n += 1
        self.size = n


class WMap(nn.Module):
    """The W tower's map input (module docs "The W tower's own inputs"; ``w_map``; state-dict prefix ``w_tower.inputs.map.``):
    W-owned tables over draft 11's raw ``paths`` columns, zero at birth. P_w(r) of a ``paths`` row mirrors the encoder's P(r)
    slot for slot (`Featurizer.path_slots`, read by the same `featurizer._Group` rule: clamp to the vocabulary, no row at the
    zero value): ``path.to_boss`` and the 14 counts, each its own number table of knot class ``M`` (``num``: ``[T, d]`` per key,
    the value rows ``ple(v) @ U_k`` for the integers 1..16 as `Tables.weight` makes them, so the same class and vocabulary as
    the encoder's own tables), ``path.rest_none`` a flag, ``E_greenkey`` and, with Wing Boots' columns, ``E_flights`` (the
    flights as `Featurizer._path` derives them). The ROOM token's row 0 adds ``E_room[symbol]`` (the raw symbol: EMERALD its
    own row, where the encoder reads ELITE plus ``room.burning``; the same information, one table fewer) and ``E_mapy[row]``;
    a MAP option's row 1 + its option row adds ``action.needs_wing`` (Wing Boots alone). `rows` gives every ``paths`` row's
    vector ``[B, R, d]``, the ROOM's extras folded into row 0 and the action's into rows 1..R-1. The bags (the next rooms'
    distributions) are not read here (the first cut). **Draft 15** (the encoder's ``route``): P_w(r) gains the 26 route
    columns, each its own number table of class ``M`` as the encoder's (the slots follow `Featurizer.path_slots`), and the
    root is read: at a row 0 that holds the root (`Featurizer.is_root`: before the act's first map click) P_w(root) reaches
    the ROOM token through a W-owned bias-free ``d x d`` map ``root`` (zero at birth, as every table here), where the
    encoders before read no node (`Featurizer._node_row`, the guard); at a node P_w(r) enters as before. A checkpoint with
    this input grown into ``route`` (``--init-grow 1``) starts the 26 tables and the map at zero: W as the checkpoint's."""

    def __init__(self, d: int, feat: Featurizer):
        super().__init__()
        if not feat.cfg.paths:
            raise ValueError("w_map (the W tower's map input) reads draft 11's paths table: it needs enc paths=1")
        self.d = d
        self.wing = bool(feat.cfg.wing)
        self.route = bool(feat.cfg.route)
        slots = list(feat.path_slots)  # (the paths columns' slots, Wing Boots' flights, draft 15's route columns: `Featurizer.__init__`)
        keys = [key for _col, kind, key in slots if kind == "num"]
        cats = [key for _col, kind, key in slots if kind == "cat"] + ["E_room", "E_mapy"]
        flags = [key for _col, kind, key in slots if kind == "flag"] + (["action.needs_wing"] if self.wing else [])
        rows = _WRows(feat.rows, cats, keys, flags)
        object.__setattr__(self, "rows", rows)  # (a plain object: no module, no state)
        self.cat = nn.ParameterDict({t: nn.Parameter(torch.zeros(n, d)) for t, n in rows.cat.items()})
        knots = feat.cfg.knots()
        T = {nr.cls: len(knots[nr.cls]) - 1 for nr in rows.num.values()}
        self.num = nn.ParameterDict({_pname(k): nn.Parameter(torch.zeros(T[nr.cls], d)) for k, nr in rows.num.items()})
        for cls, t in T.items():  # phi(v) at every integer the class's rows stand for (`Tables.__init__`)
            kn = torch.tensor(knots[cls], dtype=torch.float32)
            self.register_buffer(f"ple_{cls}", ple(torch.arange(knots[cls][0] + 1, knots[cls][-1] + 1, dtype=torch.float32), kn),
                                 persistent=False)
        self.flag = nn.ParameterDict({_pname(f): nn.Parameter(torch.zeros(d)) for f in rows.flag_row})
        # Draft 15: the root's map (``[d, d]``, applied as `F.linear`; zeros, no draw), None without ``route``.
        self.root = nn.Parameter(torch.zeros(d, d)) if self.route else None
        # The readers (`featurizer._Group` over this row space): P_w's slots as a derived block (`Featurizer._path`'s values),
        # the ROOM's symbol and row as direct reads of row 0, the action's needs_wing a direct read of its row.
        from .featurizer import _Group

        g = _Group(rows, feat.col["paths"])
        g.block("path", [(kind, key) for _col, kind, key in slots])
        self.g_path = g.finish()
        g = _Group(rows, feat.col["paths"])
        g.cat("E_room", "symbol")
        g.cat("E_mapy", "row")
        self.g_room = g.finish()
        self.g_act = None
        if self.wing:
            g = _Group(rows, feat.col["paths"])
            g.flag("action.needs_wing", "needs_wing")
            self.g_act = g.finish()
        self.col_kind = feat.col["options"]["kind"]
        self.map_kind = feat.enum["option_kind"]["MAP"]

    def weight(self) -> torch.Tensor:
        """``[rows.size, d]``: row 0 zero, then the tables in `_WRows` order (as `Tables.weight`)."""
        rows = self.rows
        first = next(iter(self.cat.values()))
        parts = [first.new_zeros(1, self.d)] + [self.cat[t] for t in rows.cat]
        parts += [getattr(self, f"ple_{nr.cls}") @ self.num[_pname(k)] for k, nr in rows.num.items()]
        parts += [self.flag[_pname(f)][None] for f in rows.flag_row]
        return torch.cat(parts, 0)

    def rows_of(self, feat: Featurizer, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """``(pw [B, R, d], okind [B, O])``: every ``paths`` row's vector (row 0 with the ROOM's extras, rows 1..R-1 with the
        action's), and whether each ``options`` row is a MAP option (the rows an action may read). No host sync; nothing
        depends on the data's values but through gathers. Row 0 is read as the current node's: the root (schema 1.26:
        ``row`` 0 before the act's first map click) reads as a zero row, as the ROOM token's P(r) does
        (`Featurizer._node_row`, the guard); under draft 15 (``route``) the root's row is read, and its P_w goes through
        the map ``root`` (its symbol 0 and row 0 add no row of ``E_room`` or ``E_mapy``)."""
        feat.check_paths(obs)  # (draft 15: a paths table narrower than the schema's is refused by name)
        paths = obs["paths"].long()
        if not self.route:
            paths = torch.cat([feat._node_row(paths[:, 0])[:, None], paths[:, 1:]], 1)
        B, R, C = paths.shape
        flat = paths.reshape(B * R, C)
        w = self.weight()
        idx = self.g_path(None, {"path": feat._path(flat)}, 0)
        pw = F.embedding_bag(idx, w, mode="sum", padding_idx=0).view(B, R, self.d)
        room = F.embedding_bag(self.g_room(paths[:, 0], {}, 0), w, mode="sum", padding_idx=0)  # [B, d]
        p0 = pw[:, :1]
        if self.route:  # draft 15: P_w(root) through the root's own map (a node's as it is)
            p0 = torch.where(feat.is_root(paths[:, 0])[:, None, None], F.linear(p0, self.root), p0)
        if self.g_act is not None:
            act = F.embedding_bag(self.g_act(flat, {}, 0), w, mode="sum", padding_idx=0).view(B, R, self.d)
            pw = torch.cat([p0 + room[:, None], pw[:, 1:] + act[:, 1:]], 1)
        else:
            pw = torch.cat([p0 + room[:, None], pw[:, 1:]], 1)
        okind = obs["options"][:, :, self.col_kind] == self.map_kind
        return pw, okind

    @staticmethod
    def prow(kind: torch.Tensor, src: torch.Tensor, action: torch.Tensor, okind: torch.Tensor, R: int) -> torch.Tensor:
        """The ``paths`` row each token reads (long, the shape of ``kind``): 0 at a ROOM token, 1 + its option row at a MAP
        option's CHOOSE_OPTION (an ACTION token whose source is an option row, `OPTION_SRC_BASE`, of kind MAP, with a
        ``paths`` row: the featurizer's rule for the action's P(r)), -1 elsewhere. ``okind [..., O]``: each token's sample's
        MAP flags per option row (`rows_of`'s, gathered to the tokens)."""
        from .featurizer import OPTION_SRC_BASE

        O = okind.shape[-1]
        srow = src - OPTION_SRC_BASE
        opt = (action >= 0) & (srow >= 0) & (srow < O)
        is_map = okind.gather(-1, srow.clamp(0, O - 1)[..., None]).squeeze(-1)
        to_map = opt & is_map & (srow + 1 < R)
        return torch.where(kind == TYPE["ROOM"], 0, torch.where(to_map, srow + 1, -1))


class WInputs(nn.Module):
    """The W tower's own inputs (module docs "The W tower's own inputs"; ``w_boss``, ``w_map``; state-dict prefix
    ``w_tower.inputs.``): what the tower adds to the trunk's per-token outputs before its first layer, at existing positions
    (no token is added, so the relations, the masks and every layout are untouched). ``boss``: an `nn.Embedding` over
    ``scalars.act_boss_id`` (the encounter coding, ``E_encounter``'s rows; row 0, no boss, the zero vector and never
    trained: ``padding_idx``), zero at birth, added to every token of the row. ``map``: `WMap`, added at the ROOM token
    (``paths`` row 0) and at each MAP option's action token (row 1 + its option row). `rows` computes a batch's per-sample
    inputs from ``obs``; `add_padded` and `add_jagged` lay them out per token for the two layouts. Zero at birth, so a
    network grown into them computes the network of before."""

    def __init__(self, d: int, boss: bool, map_: bool, feat: Featurizer):
        super().__init__()
        if not (boss or map_):
            raise ValueError("WInputs: neither w_boss nor w_map")
        self.d = d
        self.boss = None
        if boss:
            if not feat.cfg.meta:
                raise ValueError("w_boss (the W tower's boss input) reads scalars.act_boss_id, draft 7's: it needs enc meta=1")
            n_boss = feat.rows.cat["E_encounter"]  # (``_weight``: nn.Embedding's own init would draw from the global RNG)
            self.boss = nn.Embedding(n_boss, d, padding_idx=0, _weight=torch.zeros(n_boss, d))
            self.col_boss = feat.col["scalars"]["act_boss_id"]
        self.map = WMap(d, feat) if map_ else None

    def rows(self, feat: Featurizer, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The batch's per-sample inputs (``wx``): ``boss [B]`` (long, the clamped id) with the boss input; ``pw [B, R, d]``
        and ``okind [B, O]`` (`WMap.rows_of`) with the map input. Every entry is a tensor over the batch's rows, so a
        sub-batch's is an ``index_select`` (`_routed_heads`, `forward`'s buckets)."""
        out: dict[str, torch.Tensor] = {}
        if self.boss is not None:
            out["boss"] = obs["scalars"][:, self.col_boss].long().clamp(0, self.boss.num_embeddings - 1)
        if self.map is not None:
            out["pw"], out["okind"] = self.map.rows_of(feat, obs)
        return out

    def add_padded(self, wx: dict[str, torch.Tensor], kind: torch.Tensor, src: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """``[B, L, d]``: the tower's input additions of a padded batch (`Tokens`' ``kind``, ``src``, ``action`` ``[B, L]``):
        the boss vector at every token (zero at padding), the map vectors at the ROOM and MAP action tokens (`WMap.prow`)."""
        B, L = kind.shape
        add = None
        if self.boss is not None:
            add = torch.where((kind >= 0)[:, :, None], self.boss(wx["boss"])[:, None, :], 0.0)
        if self.map is not None:
            pw, okind = wx["pw"], wx["okind"]
            prow = WMap.prow(kind, src, action, okind[:, None, :].expand(B, L, okind.shape[1]), pw.shape[1])
            rows = pw.reshape(B * pw.shape[1], self.d).index_select(0, (torch.arange(B, device=kind.device)[:, None] * pw.shape[1]
                                                                        + prow.clamp(min=0)).reshape(-1)).view(B, L, self.d)
            vec = torch.where((prow >= 0)[:, :, None], rows, 0.0)
            add = vec if add is None else add + vec
        return add

    def add_jagged(self, wx: dict[str, torch.Tensor], b: torch.Tensor, kind: torch.Tensor, src: torch.Tensor, action: torch.Tensor,
                   tok: torch.Tensor, doc: torch.Tensor, total: int) -> torch.Tensor:
        """``[T, d]``: `add_padded` in the jagged layout: the flat slots' ``b``, ``kind``, ``src``, ``action`` (`Bags`) and their
        packed positions ``tok`` (`jagged.pack`'s: ``total`` for a slot of no token, a spare row dropped here), ``doc`` each
        packed position's sample (at least B at a padding position). No host sync, no data-dependent shape."""
        B = wx["boss"].shape[0] if "boss" in wx else wx["pw"].shape[0]
        add = None
        real = doc < B
        d_ok = doc.clamp(max=B - 1)
        if self.boss is not None:
            add = torch.where(real[:, None], self.boss(wx["boss"]).index_select(0, d_ok), 0.0)
        if self.map is not None:
            pw, okind = wx["pw"], wx["okind"]
            R = pw.shape[1]
            prow = WMap.prow(kind, src, action, okind.index_select(0, b), R)
            prow_tok = torch.full((total + 1,), -1, dtype=torch.long, device=kind.device).index_copy(0, tok, prow)[:total]
            rows = pw.reshape(B * R, self.d).index_select(0, d_ok * R + prow_tok.clamp(min=0))
            vec = torch.where((prow_tok >= 0)[:, None], rows, 0.0)
            add = vec if add is None else add + vec
        return add


# The WhatIf tokens' obs keys (module docs "The WhatIf tokens"; `WhatIf`): the slots' histogram, encounter code, type,
# variant and fight count, ``[B, WI_SLOTS, ...]``; a slot with ``wi_n`` 0 is masked.
WI_KEYS = ("wi_hist", "wi_enc", "wi_type", "wi_var", "wi_n")
WI_SLOTS = 32  # E_MAX of the tokens contract (docs/research/2026-10-27-whatif-build-brief.md, track A item 4)
WI_BINS = 12  # the outcome histogram's bins (death, then the HP lost in bands)
WI_TYPES = 8  # the token types: 0-5 the target set's a-f, 6 unused, 7 the pad


class WhatIf(nn.Module):
    """The WhatIf tokens' encoder (module docs "The WhatIf tokens"; ``wi`` 1), state-dict prefix ``wi.``: a slot's vector is
    ``proj([hist(12), variant, log2(n) / 6]) + type_emb[etype] + enc_vec`` (``enc_vec`` the encounter's vector from the
    featurizer's encounter table, given by the caller: `TransformerAgent._wi_encounters`). ``proj`` = Linear(14, 48) ->
    GELU -> Linear(48, d); ``type_emb`` = Embedding(8, d)."""

    FEATURES = WI_BINS + 2

    def __init__(self, d: int, hidden: int = 48):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(self.FEATURES, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.type_emb = nn.Embedding(WI_TYPES, d)

    def forward(self, hist: torch.Tensor, var: torch.Tensor, n: torch.Tensor, etype: torch.Tensor, enc_vec: torch.Tensor) -> torch.Tensor:
        """``[B, E, d]`` from ``hist [B, E, 12]``, ``var``, ``n`` and ``etype [B, E]`` and ``enc_vec [B, E, d]``."""
        dt = enc_vec.dtype
        f = torch.cat([hist.to(dt), var.to(dt)[..., None], (torch.log2(n.to(dt).clamp_min(1.0)) / 6.0)[..., None]], -1)
        return self.proj(f) + self.type_emb(etype.long().clamp(0, WI_TYPES - 1)) + enc_vec


def relations(t: Tokens) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Spec §2.5 as ``[B, 1, L, L]`` floats: two different tokens of one creature; an action and
    its source row; two different actions of one source row (siblings: one card aimed at two
    enemies, a potion's uses and its discard). And the key padding bias ``[B, 1, 1, L]``."""
    c, s = t.creature, t.src
    L = c.shape[1]
    eye = torch.eye(L, dtype=torch.bool, device=c.device)
    same = (c[:, :, None] == c[:, None, :]) & (c[:, :, None] > 0) & ~eye
    act = t.action >= 0
    shared = (s[:, :, None] == s[:, None, :]) & (s[:, :, None] > 0)
    both = act[:, :, None] & act[:, None, :]
    src = shared & (act[:, :, None] != act[:, None, :])
    sib = shared & both & ~eye
    key_bias = torch.zeros(c.shape, dtype=t.x.dtype, device=c.device).masked_fill(t.kind < 0, float("-inf"))
    f = lambda m: m[:, None].to(t.x.dtype)  # noqa: E731
    return f(same), f(src), f(sib), key_bias[:, None, None, :]


# The advantage head's architectures (``a_arch``; module docs "The advantage head"): "mlp", the MLP over each action token
# and the VALUE token; "option", the per-option and cross-option attention stages (`OptionAHead`).
A_ARCHS = ("mlp", "option")
# `OptionAHead`'s per-option stage: the pairs of a batch run in chunks of at most this many set tokens (pairs x set length),
# each chunk recomputed in the backward pass (activation checkpointing) when gradients are on.
OPTION_CHUNK_TOKENS = 1 << 17


class OptionAHead(nn.Module):
    """The advantage head's option architecture (``a_arch="option"``; module docs "The advantage head"), state-dict
    prefix ``a_head.``: ``kind_emb [K, d]`` and ``alpha [K, d]`` (K the kinds of `VALUE_HEADS` under
    ``value_heads="kind"``, else 1), both zero at birth (A = 0); ``opt_blocks`` (``opt_depth`` `Block`s, no sibling
    bias, the trunk's switches) over each legal action's own set; ``cross_blocks`` (``cross_depth``) over each sample's
    per-option outputs; ``norm`` (a LayerNorm). The blocks are drawn as `Trunk` draws its own (`init_blocks`, the depth
    the two stages' sum). `forward` gives A at a batch's action tokens."""

    def __init__(self, d: int, heads: int, opt_depth: int, cross_depth: int, kinds: int, tower_token: bool, **arch):
        super().__init__()
        if opt_depth < 1 or cross_depth < 0:
            raise ValueError(f"the option head needs opt_depth >= 1 and cross_depth >= 0, not {opt_depth} and {cross_depth}")
        self.kind_emb = nn.Parameter(torch.zeros(kinds, d))
        self.opt_blocks = nn.ModuleList([Block(d, heads, siblings=False, **arch) for _ in range(opt_depth)])
        self.cross_blocks = nn.ModuleList([Block(d, heads, siblings=False, **arch) for _ in range(cross_depth)])
        self.norm = nn.LayerNorm(d)
        self.alpha = nn.Parameter(torch.zeros(kinds, d))
        init_blocks(list(self.opt_blocks) + list(self.cross_blocks), opt_depth + cross_depth)
        self.tower_token = bool(tower_token)  # the W tower's VALUE output a token of every set (``a_tower_value``)
        self.chunk_tokens = OPTION_CHUNK_TOKENS

    def forward(self, out: torch.Tensor, t: Tokens, b: torch.Tensor, p: torch.Tensor, kind: torch.Tensor | None,
                tw: torch.Tensor | None, amp: bool, rows: torch.Tensor | None = None) -> torch.Tensor:
        """``A [N]`` at the N action tokens at ``(b, p)`` (sample, position; row-major, as ``nonzero`` gives them) of
        ``out [B, L, d]``, the trunk's outputs after its final LayerNorm (float32 or the model's dtype) over the tokens
        ``t``: ``kind [B]`` each sample's decision kind (None: the one kind), ``tw [B, d]`` the W tower's output at each
        sample's VALUE token (with ``tower_token``; else None; the caller detaches it), ``amp`` the trunk's autocast (the
        blocks run under it; A in ``out``'s dtype). ``rows [B]`` (bool; `TransformerAgent.forward`'s ``adv_rows``): the
        samples whose A is computed, the other samples' actions dropped before the chunking (A = 0 there). Uncentered."""
        B, L, d = out.shape
        if rows is not None:
            keep = rows.index_select(0, b).nonzero().flatten()
            if keep.numel() < b.shape[0]:
                a = out.new_zeros(b.shape[0])
                if keep.numel() == 0:
                    return a
                return a.index_copy(0, keep, self(out, t, b.index_select(0, keep), p.index_select(0, keep), kind, tw, amp))
        if b.shape[0] == 0:
            return out.new_zeros(0)
        k = torch.zeros(B, dtype=torch.long, device=out.device) if kind is None else kind.long()
        kb = k.clamp(0, self.alpha.shape[0] - 1).index_select(0, b)
        G = self.cross(self.options(out, t, b, p, kb, tw if self.tower_token else None, amp), b, B, amp)
        return (self.norm(G) * self.alpha.index_select(0, kb).to(G.dtype)).sum(-1)

    def options(self, out: torch.Tensor, t: Tokens, b: torch.Tensor, p: torch.Tensor, kb: torch.Tensor, tw: torch.Tensor | None,
                amp: bool) -> torch.Tensor:
        """The per-option stage: ``g [N, d]``, slot 0's output of each action's set (`forward`'s arguments, ``kb [N]``
        each action's kind). The set (`_chunk`): slot 0 ``h[a]`` (the action token's output plus ``kind_emb``); slot 1
        the action's own OPTION row (an OPTION token whose ``src`` is the action's: at most one, an OPTION row's src is
        its own; masked where there is none); with the tower token, the W tower's VALUE output; then the sample's state
        tokens (every type but ACTION and OPTION). No other action's token, no other option's row. The pairs are sorted
        by their sample's state count and cut into chunks of at most ``chunk_tokens`` set tokens, each chunk padded to
        its longest set (the padding masked); one host sync for the counts."""
        B, L, d = out.shape
        N = b.shape[0]
        flat = out.reshape(B * L, d)
        h0 = flat.index_select(0, b * L + p) + self.kind_emb.index_select(0, kb).to(flat.dtype)
        state = (t.kind >= 0) & (t.kind != TYPE["ACTION"]) & (t.kind != TYPE["OPTION"])
        order = torch.sort((~state).to(torch.int32), dim=1, stable=True).indices  # each sample's state tokens first, in order
        src_a = t.src[b, p]
        own = (t.kind.index_select(0, b) == TYPE["OPTION"]) & (t.src.index_select(0, b) == src_a[:, None]) & (src_a > 0)[:, None]
        has_o = own.any(1)
        o_pos = own.to(torch.int32).argmax(1)
        ns = state.sum(1).index_select(0, b)
        perm = torch.argsort(ns, stable=True)
        sizes = ns.index_select(0, perm).tolist()  # (the sync)
        extra = 2 + (tw is not None)
        budget = max(int(self.chunk_tokens), 1)
        parts, i = [], 0
        while i < N:
            j = i + 1
            while j < N and (j + 1 - i) * (sizes[j] + extra) <= budget:
                j += 1
            idx = perm[i:j]
            fn = functools.partial(self._chunk, t=t, order=order, ls=max(sizes[j - 1], 1), amp=amp)
            args = (flat, h0.index_select(0, idx), b.index_select(0, idx), p.index_select(0, idx), has_o.index_select(0, idx),
                    o_pos.index_select(0, idx), tw)
            if torch.is_grad_enabled():  # the chunk's activations recomputed in the backward pass: one chunk's memory at a time
                parts.append(torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                parts.append(fn(*args))
            i = j
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(N, device=perm.device)
        return torch.cat(parts).index_select(0, inv)

    def _chunk(self, flat: torch.Tensor, h0: torch.Tensor, b: torch.Tensor, p: torch.Tensor, has_o: torch.Tensor,
               o_pos: torch.Tensor, tw: torch.Tensor | None, t: Tokens, order: torch.Tensor, ls: int, amp: bool) -> torch.Tensor:
        """`options` for one chunk of C actions: their sets ``[C, S, d]`` (S = 2, the tower token, then ``ls`` state
        slots), the relation indicators of spec §2.5 over them (`relations`: ``same`` between tokens of one creature, slot
        0 included; ``src`` between slot 0 and the action's source rows; ``sib`` none), the blocks, slot 0's output."""
        C = b.shape[0]
        L = t.kind.shape[1]
        d = flat.shape[1]
        dev = flat.device
        pos = order.index_select(0, b)[:, :ls]
        rows = lambda m: m.index_select(0, b)  # noqa: E731
        kind_s = rows(t.kind).gather(1, pos)
        ok = (kind_s >= 0) & (kind_s != TYPE["ACTION"]) & (kind_s != TYPE["OPTION"])
        col = lambda v: torch.full((C, 1), v, dtype=torch.long, device=dev)  # noqa: E731
        xs = [h0[:, None], flat.index_select(0, b * L + o_pos)[:, None]]
        kinds = [col(TYPE["ACTION"]), torch.where(has_o, TYPE["OPTION"], -1)[:, None]]
        creature = [t.creature[b, p][:, None], torch.where(has_o, t.creature[b, o_pos], 0)[:, None]]
        src = [t.src[b, p][:, None], torch.where(has_o, t.src[b, o_pos], 0)[:, None]]
        action = [t.action[b, p][:, None], col(-1)]
        if tw is not None:
            xs.append(tw.index_select(0, b).to(flat.dtype)[:, None])
            kinds.append(col(TYPE["VALUE"]))
            creature.append(col(0))
            src.append(col(0))
            action.append(col(-1))
        xs.append(flat.index_select(0, ((b * L)[:, None] + pos).reshape(-1)).view(C, ls, d))
        kinds.append(torch.where(ok, kind_s, -1))
        creature.append(rows(t.creature).gather(1, pos))
        src.append(rows(t.src).gather(1, pos))
        action.append(torch.full((C, ls), -1, dtype=torch.long, device=dev))
        seq = Tokens(torch.cat(xs, 1), torch.cat(kinds, 1), torch.cat(creature, 1), torch.cat(src, 1), torch.cat(action, 1))
        same, srel, sib, key_bias = relations(seq)
        x = seq.x
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            for blk in self.opt_blocks[:-1]:
                x = blk(x, same, srel, sib, key_bias)
            g = self.opt_blocks[-1].forward_first(x, same[:, :, :1], srel[:, :, :1], key_bias)
        return g.float() if g.dtype in (torch.bfloat16, torch.float16) else g

    def cross(self, g: torch.Tensor, b: torch.Tensor, B: int, amp: bool) -> torch.Tensor:
        """The cross-option stage: ``G [N, d]``, the ``cross_blocks`` over each sample's per-option outputs ``g`` (``b``
        row-major), padded to the batch's largest legal count (the padding masked; no relation bias); ``g`` itself
        without cross blocks."""
        if not len(self.cross_blocks):
            return g
        N, d = g.shape
        dev = g.device
        cnt = torch.bincount(b, minlength=B)
        M = int(cnt.max())
        j = torch.arange(N, device=dev) - (torch.cumsum(cnt, 0) - cnt).index_select(0, b)  # each action's rank in its sample
        x = g.new_zeros(B, M, d).index_put((b, j), g)
        pad = torch.arange(M, device=dev)[None] >= cnt[:, None]
        pad[:, 0] &= cnt > 0  # (a sample without actions attends to a zero slot: its output is never read)
        key_bias = torch.zeros(B, M, dtype=g.dtype, device=dev).masked_fill(pad, float("-inf"))[:, None, None, :]
        zero = g.new_zeros(B, 1, M, M)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            for blk in self.cross_blocks:
                x = blk(x, zero, zero, zero, key_bias)
        x = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
        return x[b, j]


class TransformerAgent(nn.Module):
    """Observation tables -> ``(logits [B, 256], value [B])`` (module docs)."""

    def __init__(
        self,
        schema,
        layout: dict,
        static_tables: dict,
        vocab_names: dict,
        d_model: int = 128,
        layers: int = 3,
        heads: int = 4,
        cfg: EncodingConfig | None = None,
        pad_multiple: int = 1,
        amp: bool = False,
        buckets: int = 1,
        min_bucket: int = 256,
        value_heads: str = "shared",
        policy_heads: str = "shared",
        stacks: str = "one",
        gauntlet: nn.Module | None = None,
        gauntlet_bf16: int = 1,
        gauntlet_options: str = "roots",
        gauntlet_compile: int = 0,
        xattn: nn.Module | None = None,
        xattn_cfg: dict | None = None,
        value_dist=None,
        arch: dict | None = None,
        w_tower: int = 0,
        w_tower_detach: bool = False,
        a_head: int = 0,
        a_arch: str = "mlp",
        a_opt_depth: int = 2,
        a_cross_depth: int = 1,
        a_tower_value: int | None = None,
        wi: int = 0,
        v_tower: int = 0,
        w_boss: int = 0,
        w_map: int = 0,
    ):
        super().__init__()
        w_tower = int(w_tower)
        v_tower = int(v_tower)
        a_head = int(a_head)
        wi = int(wi)
        w_boss, w_map = int(w_boss), int(w_map)
        if w_boss not in (0, 1) or w_map not in (0, 1):
            raise ValueError(f"w_boss and w_map (the W tower's own inputs) are 0 or 1, not {w_boss} and {w_map}")
        if (w_boss or w_map) and not w_tower:
            raise ValueError("w_boss / w_map (the W tower's own inputs) enter the W tower's input: they need w_tower > 0")
        if (w_boss or w_map) and (gauntlet is not None or xattn is not None):
            raise ValueError("w_boss / w_map (the W tower's own inputs) beside --gauntlet or --xattn: unported")
        if a_head not in (0, 1):
            raise ValueError(f"a_head (the advantage head) is 0 or 1, not {a_head}")
        if wi not in (0, 1):
            raise ValueError(f"wi (the WhatIf tokens) is 0 or 1, not {wi}")
        if wi and not w_tower:
            raise ValueError("wi (the WhatIf tokens) enters the W tower's input: it needs w_tower > 0")
        if wi and (gauntlet is not None or xattn is not None):
            raise ValueError("wi (the WhatIf tokens) beside --gauntlet or --xattn: unported")
        if a_arch not in A_ARCHS:
            raise ValueError(f"a_arch (the advantage head's architecture) is one of {A_ARCHS}, not {a_arch!r}")
        if a_arch != "mlp" and not a_head:
            raise ValueError(f"a_arch={a_arch!r} is the advantage head's architecture: it needs a_head 1")
        # ``a_arch="option"``'s W tower token: by default where the agent has a tower (module docs "The advantage head").
        a_tower_value = int(bool(w_tower)) if a_tower_value is None else int(a_tower_value)
        if a_arch == "option" and a_tower_value not in (0, 1):
            raise ValueError(f"a_tower_value is 0 or 1, not {a_tower_value}")
        if a_arch == "option" and a_tower_value and not w_tower:
            raise ValueError("a_tower_value 1 reads the W tower's VALUE output: it needs w_tower > 0")
        if a_head and (gauntlet is not None or xattn is not None):
            raise ValueError("a_head (the advantage head) beside --gauntlet or --xattn: unported")
        if w_tower < 0:
            raise ValueError(f"w_tower is a number of layers >= 0, not {w_tower}")
        if w_tower and stacks != "shared":
            raise ValueError(f"w_tower (the W tower) reads W over the shared trunk: it needs stacks='shared', not {stacks!r}")
        if w_tower and (gauntlet is not None or xattn is not None):
            raise ValueError("w_tower beside --gauntlet or --xattn: unported")
        if w_tower_detach and not w_tower:
            raise ValueError("w_tower_detach detaches the W tower's input: it needs w_tower > 0")
        if v_tower < 0:
            raise ValueError(f"v_tower is a number of layers >= 0, not {v_tower}")
        if v_tower and stacks != "shared":
            raise ValueError(f"v_tower (the V tower) reads V over the shared trunk: it needs stacks='shared', not {stacks!r}")
        if v_tower and (gauntlet is not None or xattn is not None):
            raise ValueError("v_tower beside --gauntlet or --xattn: unported")
        if v_tower and a_arch == "option" and a_tower_value:
            raise ValueError("v_tower beside the option advantage head's tower token (a_tower_value 1): unported (the token is "
                             "the W tower's output, which the combat stack's pass would then take from the V tower)")
        if value_heads not in ("shared", "kind"):
            raise ValueError(f"value_heads must be shared or kind, not {value_heads!r}")
        if policy_heads not in ("shared", "kind3"):
            raise ValueError(f"policy_heads must be shared or kind3, not {policy_heads!r}")
        if stacks not in STACKS:
            raise ValueError(f"stacks must be one, shared or two, not {stacks!r}")
        if cfg is not None and cfg.s:
            raise ValueError("s=1 (the S tokens, draft 14) is the entity/action network's (--model v2): an S token lives in its "
                             "action's per-action set, which v1's one trunk over every token has no place for (encoding/v2.py)")
        self.cfg = cfg or EncodingConfig()
        self.value_heads = value_heads
        self.policy_heads = policy_heads
        self.stacks = stacks
        self.d = d_model
        self.pad_multiple = pad_multiple
        self.amp = amp  # run the trunk in bfloat16 (the encoder and the heads stay float32)
        # `forward` sorts a batch by sequence length and runs the trunk on `buckets` equal parts,
        # each padded to its own longest sample (a part has at least `min_bucket` samples).
        self.buckets, self.min_bucket = buckets, min_bucket
        self.featurizer = Featurizer(schema, layout, static_tables, vocab_names, self.cfg)
        self.cfg = self.featurizer.cfg  # resolved against the schema (draft 11's `wing`)
        self.encoder = TokenEncoder(self.featurizer.rows, d_model, self.cfg)
        unknown = sorted(set(arch or {}) - set(ARCH))
        if unknown:
            raise ValueError(f"unknown architecture switches {unknown} (have: {sorted(ARCH)})")
        self.arch = {**ARCH, **(arch or {})}  # the trunk's switches (`Block`)
        self.trunk = Trunk(d_model, layers, heads, siblings=self.cfg.siblings, **self.arch)
        if policy_heads == "shared":
            self.w_pi = nn.Linear(d_model, d_model, bias=False)
            nn.init.orthogonal_(self.w_pi.weight, 0.01)
        else:  # one matrix per group (`POLICY_GROUPS`), the state dict's `w_pi.weight` [3, d, d]
            self.w_pi = GroupLinear(d_model, len(POLICY_GROUPS), 0.01)
        outputs = VALUE_HEADS if value_heads == "kind" else 1
        a_outputs = outputs  # the advantage head's: one per kind as the critics' (a scalar each, whatever ``value_dist``)
        # ``value_dist`` (a `valuedist.ValueDist`; ``--value-dist hlgauss``, module docs "The HL-Gauss value head"): each
        # HL critic's last layer gives M logits per output (``value_dist.has``: both critics, or one of them, the other
        # scalar); None: the scalar head of before (one number per output).
        self.value_dist = value_dist
        if value_dist is not None and value_dist.critics != "both" and stacks == "one":
            raise ValueError(f"value_dist with critics {value_dist.critics!r} under one stack (stacks='one'): its one critic v is every "
                             "row's value, so 'v' is the head of 'both' and 'w' names no critic; pass critics 'both'")
        widths = {name: outputs * (value_dist.bins if value_dist is not None and value_dist.has(name) else 1) for name in ("v", "w")}
        self.v = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, widths["v"]))
        # `stacks="shared"` and `"two"`: the macro stack's critic W, shaped as `v` (state-dict prefix
        # `w.`); made after `v`, so a `one` model's initialisation draws as before.
        self.w = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, widths["w"])) if stacks != "one" else None
        if value_dist is not None:  # the two critics' supports (row 0 `v`'s, row 1 `w`'s), rebuilt from the run's arguments
            # The HL heads' last layers start at zero (after their draws, so every other weight is drawn as before): uniform
            # logits, so a fresh head's value is its range's middle at every state (a warm start's fresh head likewise); a
            # scalar critic keeps its draw.
            with torch.no_grad():
                for name, head in (("v", self.v), ("w", self.w)):
                    if head is not None and value_dist.has(name):
                        head[-1].weight.zero_()
                        head[-1].bias.zero_()
            self.register_buffer("value_edges", value_dist.edges(), persistent=False)
            self.register_buffer("value_centres", value_dist.centres(), persistent=False)
            self.register_buffer("value_sigma", value_dist.sigmas(), persistent=False)
        # ``w_tower`` (module docs "The W tower"): W's own layers over the trunk's outputs (state-dict prefix ``w_tower.``),
        # drawn under a forked RNG (every other weight draws as the flag-off model's); None: the model of before.
        self.w_tower = None
        self.w_tower_detach = bool(w_tower_detach)
        if w_tower:
            with torch.random.fork_rng(devices=[]):
                self.w_tower = WTower(d_model, w_tower, heads, siblings=self.cfg.siblings, **self.arch)
            # ``w_boss`` / ``w_map`` (module docs "The W tower's own inputs"): the tower's own inputs (state-dict prefix
            # ``w_tower.inputs.``), zero at birth (no draw: every other weight is the flag-off model's); None: the tower of before.
            if w_boss or w_map:
                self.w_tower.inputs = WInputs(d_model, bool(w_boss), bool(w_map), self.featurizer)
        # ``v_tower`` (module docs "The V tower"): V's own layers (state-dict prefix ``v_tower.``), drawn under a forked RNG with
        # its own seed (every other weight draws as the flag-off model's, and its weights are not the W tower's draws); None:
        # the model of before.
        self.v_tower = None
        if v_tower:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed((torch.initial_seed() + 0x56544F57) & ((1 << 63) - 1))
                self.v_tower = WTower(d_model, v_tower, heads, siblings=self.cfg.siblings, **self.arch)
        # ``wi`` (module docs "The WhatIf tokens"): the tokens' encoder (state-dict prefix ``wi.``), drawn under a forked RNG
        # with its own seed (every other weight draws as the flag-off model's); None: the model of before.
        self.wi = None
        if wi:
            if not self.cfg.paths:
                raise ValueError("wi (the WhatIf tokens) reads the featurizer's encounter table, draft 11's: it needs enc paths=1")
            with torch.random.fork_rng(devices=[]):  # (the CPU generator alone; not the tower's or the A head's draws)
                torch.default_generator.manual_seed((torch.initial_seed() + 0x57494649) & ((1 << 63) - 1))
                self.wi = WhatIf(d_model)
        # ``a_head`` (module docs "The advantage head"): under ``a_arch="mlp"`` an MLP over each action token's output and its
        # sample's VALUE output, its last layer zero; under ``"option"`` the per-option and cross-option stages
        # (`OptionAHead`), ``alpha`` zero (A = 0 at birth either way: a grown checkpoint plays as before); state-dict prefix
        # ``a_head.``, drawn under a forked RNG (every other weight draws as the flag-off model's); None: the model of before.
        self.a_head = None
        self.a_arch = a_arch
        if a_head:
            with torch.random.fork_rng(devices=[]):  # (the CPU generator alone: the fork restores it, the CUDA ones are untouched)
                torch.default_generator.manual_seed((torch.initial_seed() + 0x41484541) & ((1 << 63) - 1))  # not the tower's draws
                if a_arch == "mlp":
                    self.a_head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, a_outputs))
                else:
                    self.a_head = OptionAHead(d_model, heads, int(a_opt_depth), int(a_cross_depth), a_outputs, bool(a_tower_value),
                                              **self.arch)
            if a_arch == "mlp":
                with torch.no_grad():
                    self.a_head[-1].weight.zero_()
                    self.a_head[-1].bias.zero_()
        # `value_logits()`: the critics return their M logits instead of the expectation (the learner's passes).
        object.__setattr__(self, "_value_logits", False)
        # `stacks="two"`: the macro stack's trunk and policy matrix (`trunk_m.`, `w_pi_m.`), made
        # after everything a `shared` model has, so its draws are a `shared` model's.
        self.trunk_m = self.w_pi_m = None
        if stacks == "two":
            self.trunk_m = Trunk(d_model, layers, heads, siblings=self.cfg.siblings, **self.arch)
            if policy_heads == "shared":
                self.w_pi_m = nn.Linear(d_model, d_model, bias=False)
                nn.init.orthogonal_(self.w_pi_m.weight, 0.01)
            else:
                self.w_pi_m = GroupLinear(d_model, len(POLICY_GROUPS), 0.01)
        # ``--gauntlet``: the frozen deck evaluator, kept out of the module registry (no state dict, no parameters(),
        # no optimizer, no EMA; `_apply` moves it), and its two zero-initialised projections, made last from zeros
        # (no draw: the other weights are the flag-off model's). `gauntlet` module docs.
        object.__setattr__(self, "gauntlet", None)
        self.gauntlet_g = self.gauntlet_a = None
        if gauntlet_options not in G.OPTION_MODES:
            raise ValueError(f"--gauntlet-options is roots or all, not {gauntlet_options!r}")
        self.gauntlet_options = gauntlet_options  # where the options are priced (`gauntlet_line`)
        self.gauntlet_compile = int(gauntlet_compile)  # 1: `compile_trunk` compiles the evaluator too (`gauntlet.Evaluator`)
        if gauntlet is not None:
            ev = G.Evaluator(gauntlet, bf16=gauntlet_bf16)
            object.__setattr__(self, "gauntlet", ev)
            self.gauntlet_g = G.Projection(ev.dim, d_model)
            self.gauntlet_a = G.Projection(ev.dim, d_model)
            self.featurizer.enable_gauntlet()
        # ``--xattn``: the per-option cross-attention block (`xattn` module docs), made last under a forked RNG (the
        # other weights draw as the flag-off model's), and its frozen evaluator, kept out of the module registry as
        # the deck evaluator is (no state dict, no parameters(), no optimizer; `_apply` moves it).
        object.__setattr__(self, "xattn_net", None)
        self.xattn = None
        if xattn is not None:
            if gauntlet is not None:
                raise ValueError("--xattn and --gauntlet: one evaluator path per model (docs/research/2026-10-16-option-xattn-design.md 2.3)")
            xc = XA.config_of(xattn, **(xattn_cfg or {}))
            unknown = [k for k in xc.kinds if k not in self.featurizer.enum["decision_kind"]]
            if unknown:
                raise ValueError(f"--xattn-kinds: no decision kind {', '.join(unknown)}")
            self.featurizer.enable_xattn(xc)
            with torch.random.fork_rng(devices=[]):
                self.xattn = XA.OptionXAttn(d_model, xc, mixer=self.cfg.mixer)
            object.__setattr__(self, "xattn_net", XA.frozen(xattn))
        # The block's pass as the eager jagged passes call it (`compile_trunk` swaps in a compiled twin).
        object.__setattr__(self, "_xattn_fn", None if self.xattn is None else self.xattn.packed)
        # The pre-pass's two halves (`xattn.prepare`'s ``fns``): eager, or compiled twins after `compile_trunk`.
        object.__setattr__(self, "_xattn_prep", None)
        self.col_kind = self.featurizer.col["scalars"]["decision_kind"]
        self.col_turn = self.featurizer.col["scalars"]["turn"]
        if policy_heads == "kind3":
            names = schema.enums["decision_kind"]
            unknown = [n for n in names if n not in OUT_OF_COMBAT_GROUP]
            if unknown:
                raise ValueError(f"policy_heads='kind3': decision kinds without a group (OUT_OF_COMBAT_GROUP): {unknown}")
            group = torch.full((max(schema.enum_sizes["decision_kind"], len(names)),), POLICY_GROUPS.index("other"), dtype=torch.long)
            group[: len(names)] = torch.tensor([OUT_OF_COMBAT_GROUP[n] for n in names])
            self.register_buffer("kind_group", group, persistent=False)
        # `compile_trunk` swaps in compiled twins; kept out of the module registry (one state dict).
        object.__setattr__(self, "_trunk", self.trunk)
        object.__setattr__(self, "_trunk_jagged", self.trunk.forward_jagged)
        object.__setattr__(self, "_trunk_m", self.trunk_m)
        object.__setattr__(self, "_trunk_m_jagged", None if self.trunk_m is None else self.trunk_m.forward_jagged)
        object.__setattr__(self, "_w_tower", self.w_tower)
        object.__setattr__(self, "_w_tower_jagged", None if self.w_tower is None else self.w_tower.forward_jagged)
        object.__setattr__(self, "_v_tower", self.v_tower)
        object.__setattr__(self, "_v_tower_jagged", None if self.v_tower is None else self.v_tower.forward_jagged)
        object.__setattr__(self, "compiled", False)
        # `compile_featurizer`: the compiled featurizer of the eager jagged passes, or None (eager).
        object.__setattr__(self, "_featurize_compiled", None)
        # The layout of the forward pass (`use_layout`): "padded" (the length-bucketed padded
        # batch, the model of before) or "jagged" (`jagged`; inference passes up to a batch size
        # replayed as CUDA graphs, `graphs.StaticRunner`), and that of the passes with gradients.
        object.__setattr__(self, "layout", "padded")
        object.__setattr__(self, "train_layout", "padded")
        object.__setattr__(self, "static", None)
        # `eager_padded`: the padded pass through the eager modules whatever the layout; `a_only`: that, with the trunk, the
        # tower, the policy and the critics under no_grad (the advantage head's own training pass; module docs "The
        # advantage head").
        object.__setattr__(self, "_eager_padded", False)
        object.__setattr__(self, "_a_only", False)
        # The inference kernels (`use_kernels`): the encoder in bfloat16 under the leaf passes' amp (`TokenEncoder.embed`;
        # 0, 1 or 2); the attention kernel and the fused GELU live on the trunks and the tower.
        object.__setattr__(self, "amp_encoder", 0)
        # `use_kernels`' combo_kernels: the passes without gradients through `_combo_pass` (the jagged pass compiled with
        # Inductor's horizontal fusion, from `compile_trunk`'s arguments); off, `_jagged_compiled`.
        object.__setattr__(self, "combo_kernels", False)
        object.__setattr__(self, "_jagged_combo", None)
        object.__setattr__(self, "_compile_kwargs", {})

    def use_kernels(self, attn: str = "flex", amp_encoder: int = 0, fused_gelu: bool = False, combo_kernels: bool = False,
                    fused_featurizer: bool = False, block: str = "torch") -> None:
        """The inference passes' kernels (the trainer's ``--attn-kernel``, ``--amp-encoder``, ``--fused-gelu``,
        ``--combo-kernels``, ``--fused-featurizer``, ``--block-kernel``; the briefs docs/research/2026-10-24-leaf-pass-kernels-brief.md,
        2026-10-24-fused-featurizer-brief.md and 2026-11-07-fused-integration-brief.md): ``attn`` one of `jagged.KERNELS` (the jagged attention kernel
        of the passes without gradients; "flex_tuned" is the same arithmetic under another accumulation order);
        ``amp_encoder`` (under the leaf passes' amp: 1 the token encoder's mixers in bfloat16, `TokenEncoder.embed`, the
        tokens float32; 2 the tokens into the trunk in bfloat16 too, its residual stream bfloat16; numerics changes the
        evaluation shares only when told); ``fused_gelu`` (the blocks' first MLP GEMM with GELU in its epilogue:
        `Block._mlp`, cuBLASLt's tanh GELU, one rounding fewer); ``combo_kernels`` (the compiled jagged passes without
        gradients through `_combo_pass`: the same function compiled with Inductor's horizontal fusion, independent kernels
        launched as one; needs `compile_trunk`); ``fused_featurizer`` (in the compiled jagged passes without gradients every
        token type's bag by the Triton kernel `bags.bags_all`, a launch per type: the bag kernel's sums bit for bit, instead
        of an extern embedding_bag kernel per type; needs `compile_trunk` and CUDA); ``block`` one of `BLOCK_KERNELS` (the
        blocks' kernels in the jagged inference passes on CUDA under the leaf passes' bfloat16 autocast, `kernels_in_use`;
        module docs "The leaf passes' kernels"; docs/research/2026-11-07-fused-leaf-pass-design.md): "attn" the attention as
        the Triton kernel `fused_attn.doc_attn` (every head in one program, the document mask and the relations once per tile
        pair, over the 16-token block mask and the packed attributes as "flex_tuned" packs them), the rest of the block as
        before (``fused_gelu`` honoured); "fused" the whole block as the Triton kernels of `fused_mlp` and `fused_attn`
        (`Block.forward_jagged`; the GEMM weights' bfloat16 copies cached by `fused_refresh`), under which the blocks read
        neither ``attn`` (their attention is `doc_attn`) nor ``fused_gelu`` (their GELU is the erf one, rounded once). Both are
        numerics flags (another accumulation order; the fused MLP's one rounding): the argmax moves at near ties alone
        (tools/speed/pass_parity.py). Refused (ValueError, `block_kernel_refusal`): a network with the architecture switches
        (`ARCH`), shapes the kernels do not take, an install without Triton, an agent off CUDA. None touches a pass with gradients, the
        padded layout's passes, nor the bridge. The defaults are the kernels of before, bit for bit. Drops the runner's
        graphs when a setting changes (they hold the kernels they were captured with); the compiled pass recompiles on its
        guards."""
        if attn not in jagged.KERNELS:
            raise ValueError(f"attn (the attention kernel) must be one of {jagged.KERNELS}, not {attn!r}")
        why = block_kernel_refusal(block, self)
        if why is not None:
            raise ValueError(why)
        amp_encoder = int(amp_encoder)
        if amp_encoder not in (0, 1, 2):
            raise ValueError(f"amp_encoder is 0, 1 (the mixers in bfloat16) or 2 (the residual stream too), not {amp_encoder}")
        if amp_encoder and (self.gauntlet is not None or self.xattn is not None):
            raise ValueError("amp_encoder beside --gauntlet or --xattn: unported (their features join the float32 tokens)")
        if fused_gelu and self.arch.get("mlp", "gelu") != "gelu":
            raise ValueError(f"fused_gelu fuses the GELU MLP's first layer: the trunk's MLP is {self.arch['mlp']!r}")
        if combo_kernels and not self.compiled:
            raise ValueError("combo_kernels compiles the jagged inference pass with Inductor's horizontal fusion: it needs "
                             "compile_trunk (a compiled jagged pass)")
        if fused_featurizer and not self.compiled:
            raise ValueError("fused_featurizer sums the compiled jagged pass's bags with a Triton kernel: it needs compile_trunk "
                             "(a compiled jagged pass)")
        if combo_kernels:  # (the wrapper made now: compile_trunk's arguments that cannot take the option are refused here)
            self._combo_pass()
        mods = [m for m in (self.trunk, self.trunk_m, self.w_tower, self.v_tower) if m is not None]
        changed = (self.amp_encoder != amp_encoder or self.combo_kernels != bool(combo_kernels)
                   or self.encoder.fused_bags != bool(fused_featurizer)
                   or any(m.attn != attn or m.fused_gelu != bool(fused_gelu) or m.block_kernel != block for m in mods))
        object.__setattr__(self, "amp_encoder", amp_encoder)
        object.__setattr__(self, "combo_kernels", bool(combo_kernels))
        self.encoder.fused_bags = bool(fused_featurizer)
        for m in mods:
            m.attn = attn
            m.fused_gelu = bool(fused_gelu)
            m.block_kernel = block
        self._fused_refresh()  # the fused blocks' bfloat16 weights made (or dropped) now; refreshed before every pass
        if changed and self.static is not None:
            self.static.reset()

    def _fused_refresh(self) -> bool:
        """`fused_refresh` on the trunks and the towers: the fused blocks' bfloat16 GEMM weights (``block="fused"``), made or
        refreshed before a jagged inference pass, outside the compiled function and the graphs (`jagged_heads`, the runner's
        `graphs.StaticRunner._replay`). True when a copy was reallocated (the graphs then read the old ones: the runner drops them)."""
        moved = False
        for m in (self.trunk, self.trunk_m, self.w_tower, self.v_tower):
            if m is not None and fused_refresh(m):
                moved = True
        return moved

    def _combo_pass(self):
        """`use_kernels`' combo_kernels pass: `_jagged` compiled as `compile_trunk` compiles it, with Inductor's
        ``combo_kernels`` option on (horizontal fusion: the scheduler's independent kernels, the featurizer's gathers and
        index ops, the copies and fills, the LayerNorms of separate sub-graphs, run as one launch each), from its own copy of
        the code object (its own Dynamo cache: the plain pass's variants and its recompile budget untouched); made once per
        `compile_trunk` (the wrapper; Dynamo compiles on the first call). A merged group of reductions (the LayerNorms)
        takes one launch configuration from its largest member (torch's `triton_combo_kernel.select_combo_heuristics`), and
        a float32 LayerNorm's bits follow its (XBLOCK, num_warps) tree, so the pass equals the plain compile's as measured
        (tools/speed/combo_parity.py on the card and torch at hand), not by construction; Inductor's
        ``combo_kernels_pointwise_only`` (through `compile_trunk`'s options) would keep the reductions out of the groups."""
        fn = self._jagged_combo
        if fn is None:
            kw = dict(self._compile_kwargs)
            if kw.get("backend", "inductor") != "inductor" or "mode" in kw:
                raise ValueError(f"combo_kernels is an Inductor option: compile_trunk's arguments {kw} do not take it")
            import torch._inductor.config as inductor_config  # (a torch without the option is refused here, not at the first pass)

            if not hasattr(inductor_config, "combo_kernels"):
                raise ValueError(f"combo_kernels needs Inductor's combo_kernels option, which torch {torch.__version__} lacks")
            opts = {**(kw.pop("options", None) or {}), "combo_kernels": True}
            base = TransformerAgent._jagged
            code = base.__code__.replace(co_name=f"{base.__name__}_combo")
            copy = types.FunctionType(code, base.__globals__, code.co_name, base.__defaults__, base.__closure__)
            fn = torch.compile(types.MethodType(copy, self), dynamic=True, options=opts, **kw)
            object.__setattr__(self, "_jagged_combo", fn)
        return fn

    @property
    def tables(self) -> list[str]:
        """The observation tables this agent reads (what the trainer copies to the device)."""
        return (list(TABLES) + (list(META_TABLES) if self.cfg.meta else []) + (list(PATHS_TABLES) if self.cfg.paths else [])
                + (list(DRAW_TABLES) if self.cfg.draw else []) + ([XA.X.ACT_DECK] if self.xattn is not None else []))

    def zero_on_grow(self) -> list[str]:
        """The parameters `--init-grow` starts at zero when the checkpoint lacks them: draft 8's
        history keys, draft 9's act table and held-card key and draft 10's flags, summands added to
        tokens the checkpoint already has (GLOBAL, POWER; PLAYER, MAPNODE, OPTION and ACTION), so
        the grown model computes the checkpoint's function until training moves them
        (`eval.grow_state`; draft 9's POWER card reuses ``E_card``, whose row 0, every power's but
        Stasis's, is the zero vector; draft 10 reads the burning elite's EMERALD as the ELITE the
        checkpoint knows). The tables of new token types keep their initial values, except draft
        11's: its P(r) keys, ``E_greenkey`` and ``path.rest_none`` (summands of a MAP option's
        CHOOSE_OPTION, a token the checkpoint has, which then reads as the checkpoint's) and the
        ROOM token's own ``room.burning`` and bag maps, so the new token starts as the
        checkpoint's MAPNODE type row and mixer (`grow_rows`, `eval.GROW_SOURCES`) over its trained
        ``E_room`` and ``E_mapy`` rows of the node: a map node, which the trunk knows. The start is
        not the checkpoint's function (the MAPNODE tokens are gone, a ROOM token sits in every act
        decision's attention); measured on ts_cx's 209.7M (notes/design.md "Encoding draft 11"). Wing
        Boots' ``E_flights`` and ``action.needs_wing`` (schema 1.20) are summands of the ROOM token and
        a MAP option's action: zero, a schema-1.19 draft-11 checkpoint keeps its function wherever
        ``green_key`` is unchanged (every state without Wing Boots). Draft 12's number keys (CARD's
        draw odds, PLAYER's next-turn numbers; schema 1.21) are summands of tokens every checkpoint
        has: zero, the grown model computes the checkpoint's function on every observation. So are
        draft 13's (MONSTER's escrow keys; schema 1.24). **Draft 15** (``route``; schema 1.26): P(r)'s 26
        route keys (summands of the ROOM token and of a MAP option's action, tokens a draft-11
        checkpoint has) and the root's map ``encoder.room_root.weight`` start at zero. The W tower's
        own route tables and root map (``w_map``: ``w_tower.inputs.map.*``) are **not** named here:
        like every tensor of the tower's inputs they are zero at birth, so `eval.grow_state` keeps
        them as they are and reports them ``(new)`` (what `distill_train`'s ``--refit 1 --w-map 1``
        accepts as the tower's own). So a draft-11+ checkpoint grown into ``route`` computes the
        checkpoint's function on **every observation of schema 1.26**: the logits, the routed value,
        V and W, bit for bit wherever each token is embedded on its own (the static-slot passes: the
        jagged layout's passes without gradients, graphed or not; the padded pass with the encoder's
        dedup off), and equal up to the dedup's own order noise where the distinct bags are shared
        (the padded pass with it on: the distinct bags are ordered by a hash of their row indices,
        which the new rows shift; `tests/test_encoding.same_function`, `tests/test_map_route.py`;
        the review: the checkpoint under the grown model's order equals the grown model bit for
        bit). A node's ROOM token and a MAP action gain rows of zero tables;
        at the root (Neow's decisions, an act's first map screen) the ROOM token carries P(root)
        through a zero map, so it is the checkpoint's "no current node", which the guard gave it
        before (`Featurizer._node_row`). What a schema-1.26 env changes for the checkpoint itself
        (the counts under a charged Wing Boots) is the schema's change, not the growth's."""
        c = self.cfg
        keys = inventory.num_keys(True, True)[len(inventory.num_keys(True)) :] if c.history else []
        cats: list[str] = []
        if c.acts:  # what the acts layer adds over the lower drafts in force
            keys = keys + inventory.num_keys(c.meta, c.history, True)[len(inventory.num_keys(c.meta, c.history)) :]
            lower = inventory.cat_tables(c.meta, c.history)
            cats = [t for t in inventory.cat_tables(c.meta, c.history, True) if t not in lower]
        flags: list[str] = []
        if c.final:  # draft 10 adds flags alone, after every other
            flags = inventory.flags(c.meta, c.history, c.acts, True)[len(inventory.flags(c.meta, c.history, c.acts)) :]
        if c.paths:  # draft 11 adds its own keys, tables and flags after every other (Wing Boots' last), and the bag maps
            low, up = (c.meta, c.history, c.acts, c.final), (True, bool(c.wing))
            keys = keys + inventory.num_keys(*low, *up)[len(inventory.num_keys(*low)) :]
            cats = cats + [t for t in inventory.cat_tables(*low, *up) if t not in inventory.cat_tables(*low)]
            flags = flags + inventory.flags(*low, *up)[len(inventory.flags(*low)) :]
        if c.draw:  # draft 12 adds number keys alone, after every other
            low = (c.meta, c.history, c.acts, c.final, c.paths, bool(c.wing))
            keys = keys + inventory.num_keys(*low, True)[len(inventory.num_keys(*low)) :]
        if c.gold:  # draft 13 adds number keys alone, after every other (draft 12's included)
            low = (c.meta, c.history, c.acts, c.final, c.paths, bool(c.wing), c.draw)
            keys = keys + inventory.num_keys(*low, True)[len(inventory.num_keys(*low)) :]
        if c.route:  # draft 15 adds number keys alone, after every other (draft 14's included), and the root's map
            low = (c.meta, c.history, c.acts, c.final, c.paths, bool(c.wing), c.draw, c.gold, c.s)
            keys = keys + inventory.num_keys(*low, True)[len(inventory.num_keys(*low)) :]
        names = [f"encoder.tables.num.{_pname(k)}" for key, _cls, signed in keys for k in ((key, key + "-") if signed else (key,))]
        maps = [f"encoder.room_bags.{b}.weight" for b in S.ROOM_BAGS] if c.paths else []
        maps += ["encoder.room_root.weight"] if c.route else []
        # ``--gauntlet``: the projections of the deck evaluator's features (zero from the start anyway).
        proj = ["gauntlet_g.weight", "gauntlet_a.weight"] if self.gauntlet is not None else []
        # ``--xattn``: the block's readout P (zero from the start anyway; the Y tokens' tables are a new token type's,
        # outside the trunk's input: they keep their initial values).
        proj += ["xattn.readout.weight"] if self.xattn is not None else []
        return names + [f"encoder.tables.cat.{t}" for t in cats] + [f"encoder.tables.flag.{_pname(f)}" for f in flags] + maps + proj

    def grow_rows(self) -> dict[str, dict[int, int]]:
        """`--init-grow`'s row copies (`eval.grow_state`): a grown table's new row -> the
        checkpoint's row it starts as. Draft 11: ``E_type``'s ROOM row from MAPNODE's (with its
        mixer, `eval.GROW_SOURCES`), so the new token meets the trunk as the map node it is; a
        random type row moved the checkpoint's greedy action at 9% of combat decisions, this one at
        1% (ts_cx 209.7M, `tests/map_paths_probe.py`)."""
        if not self.cfg.paths:
            return {}
        return {"encoder.tables.cat.E_type": {TYPE["ROOM"]: TYPE["MAPNODE"]}}

    @contextlib.contextmanager
    def gauntlet_line(self):
        """The passes of a search's lines (`search.Lookahead`'s leaves; `gauntlet` module docs "Options at the
        roots"): under ``--gauntlet-options roots`` (the default) they price no option, every deck still evaluated;
        under ``all``, and without ``--gauntlet``, nothing changes. Restores the featurizer's switch on exit."""
        f = self.featurizer
        old = f.gauntlet_options
        if self.gauntlet is not None and self.gauntlet_options == "roots":
            f.gauntlet_options = False
        try:
            yield
        finally:
            f.gauntlet_options = old

    def set_train_dropout(self, p: float, scope: str = "all") -> int:
        """The training-only residual dropout at rate ``p`` (distill_train's ``--dropout``): every `Block` of the trunk (both
        trunks under ``stacks="two"``) and of the towers (``scope`` "all": the W tower's and the V tower's), or of the W tower alone ("tower": a head-only
        refit's, whose frozen trunk then feeds the tower its exact features), drops each residual branch's output (the
        attention's after ``proj``, the MLP's) with probability ``p`` while the module is in training mode
        (`Block._dropout`); evaluation mode, and so every inference path, is untouched. A plain attribute of each block,
        never saved: a checkpoint loads with 0 whatever it was trained with. Returns the blocks set."""
        if not 0.0 <= p < 1.0:
            raise ValueError(f"the dropout rate is in [0, 1), not {p}")
        if scope not in ("all", "tower"):
            raise ValueError(f"the dropout scope is all or tower, not {scope!r}")
        if scope == "tower" and self.w_tower is None:
            raise ValueError("dropout scope tower: the network has no W tower")
        mods = (self.w_tower,) if scope == "tower" else (self.trunk, self.trunk_m, self.w_tower, self.v_tower)
        blocks = [b for m in mods if m is not None for b in m.blocks]
        for blk in blocks:
            blk.drop = float(p)
        return len(blocks)

    def compile_trunk(self, **kwargs) -> None:
        """torch.compile the trunk alone (the featurizer's shapes depend on the data), with
        dynamic shapes: the batch and the sequence length change from call to call. Under
        ``stacks="two"`` both trunks (the compiled jagged pass takes the stack as an argument, so it
        specialises once per stack). Raises Dynamo's recompile limits to `BLOCK_RECOMPILE_LIMIT` (process-wide, every
        caller: the fused block kernels' variants, below)."""
        object.__setattr__(self, "_trunk", torch.compile(self.trunk, dynamic=True, **kwargs))
        object.__setattr__(self, "_trunk_jagged", torch.compile(self.trunk.forward_jagged, dynamic=True, **kwargs))
        if self.trunk_m is not None:
            object.__setattr__(self, "_trunk_m", torch.compile(self.trunk_m, dynamic=True, **kwargs))
            object.__setattr__(self, "_trunk_m_jagged", torch.compile(self.trunk_m.forward_jagged, dynamic=True, **kwargs))
        if self.w_tower is not None:  # the W tower's twins for the eager passes (the compiled whole pass inlines the module's)
            object.__setattr__(self, "_w_tower", torch.compile(self.w_tower, dynamic=True, **kwargs))
            object.__setattr__(self, "_w_tower_jagged", torch.compile(self.w_tower.forward_jagged, dynamic=True, **kwargs))
        if self.v_tower is not None:  # the V tower's likewise
            object.__setattr__(self, "_v_tower", torch.compile(self.v_tower, dynamic=True, **kwargs))
            object.__setattr__(self, "_v_tower_jagged", torch.compile(self.v_tower.forward_jagged, dynamic=True, **kwargs))
        object.__setattr__(self, "_jagged_compiled", torch.compile(self._jagged, dynamic=True, **kwargs))
        # The pass's compiled variants: a stack, an amp state and, under a fused block kernel (`use_kernels`' ``block``), the exact
        # passes' documents' tiles against the graphed passes' block ranges (`forward_jagged`'s ``max_docs``): up to eight, Dynamo's
        # default limit, past which a pass runs eagerly in silence; room above it (`BLOCK_RECOMPILE_LIMIT`), set here before the
        # first compile (a change of Dynamo's config after it recompiles what is cached), as the cross-attention's variants get below.
        for knob in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, knob):
                setattr(torch._dynamo.config, knob, max(getattr(torch._dynamo.config, knob), BLOCK_RECOMPILE_LIMIT))
        object.__setattr__(self, "_compile_kwargs", dict(kwargs))
        object.__setattr__(self, "_jagged_combo", None)
        if self.combo_kernels:
            self._combo_pass()
        if self.gauntlet is not None and self.gauntlet_compile:  # --gauntlet-compile 1 (`gauntlet.Evaluator`): eager else
            self.gauntlet.compile(**kwargs)
        if self.xattn is not None:  # the block's packed pass for the eager jagged passes (the learner's)
            object.__setattr__(self, "_xattn_fn", torch.compile(self.xattn.packed, dynamic=True, **kwargs))
            # The pre-pass's integer work fused (its hundreds of small kernels per pass) and the evaluator's chunk
            # compiled with static widths, a code object per width pair (`xattn.EvaluatorChunks`).
            object.__setattr__(self, "_xattn_prep", (torch.compile(XA.prepare_units, dynamic=True, **kwargs),
                                                     torch.compile(XA.prepare_groups, dynamic=True, **kwargs),
                                                     XA.EvaluatorChunks(**kwargs)))
            # The compiled pass with a group and without one (a pass with no group runs no block) doubles its variants
            # per stack and amp state: room above Dynamo's default limit of 8 (`xattn.RECOMPILE_LIMIT`; ppo.py raises it
            # alike for --gauntlet).
            for knob in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, knob):
                    setattr(torch._dynamo.config, knob, max(getattr(torch._dynamo.config, knob), XA.RECOMPILE_LIMIT))
        object.__setattr__(self, "compiled", True)
        if self.static is not None:
            self.static.reset()

    def compile_featurizer(self, **kwargs) -> None:
        """torch.compile the featurizer of the jagged passes that run eagerly (module docs "The
        learner's host gaps"; the trainer's ``--learn-compile``): the learner's exact passes, whose
        bag deduplication (`TokenEncoder.embed`) syncs with the host, so the whole pass cannot be
        one compiled function as an inference pass is (`compile_trunk`). Eager, the featurizer is
        about 1,500 small kernels per sub-batch, launch-bound (8-13 ms of host per call, compiled
        1.2-2.8: notes/design.md "Speed track B as built"). One compiled function, dynamic shapes
        (`featurize`); its bags equal the eager featurizer's bit for bit (integer work, one float64
        division). The passes compiled whole (`compile_trunk`'s) inline the featurizer as before."""
        object.__setattr__(self, "_featurize_compiled", torch.compile(self._featurize, dynamic=True, **kwargs))

    def _featurize(self, obs: dict[str, torch.Tensor], caps: dict[str, int]) -> tuple:
        """`Featurizer.forward` with ``caps`` as tensors alone (what `compile_featurizer` compiles;
        `featurize` rebuilds the `Bags`)."""
        bags = self.featurizer(obs, caps=caps)
        return (bags.lengths, bags.idx, bags.frac, bags.b, bags.pos, bags.kind, bags.creature, bags.src, bags.action, bags.counts,
                bags.valid, bags.mix, bags.gauntlet)

    def featurize(self, obs: dict[str, torch.Tensor], caps: dict[str, int]) -> Bags:
        """``self.featurizer(obs, caps=caps)``, through the compiled function when
        `compile_featurizer` made one: the same `Bags` bit for bit. The compiled function sees every
        type's slots padded to at least 2 (Dynamo specialises the ints 0 and 1: a recompile per
        pattern of empty token types, and past its limit an eager pass), and the slots past
        ``caps`` are cut off again here (a type's extra slots come after its tokens, each type's
        slots contiguous: `Featurizer.forward`), so the bags are those of ``caps`` exactly."""
        fn = self._featurize_compiled
        if fn is None:
            return self.featurizer(obs, caps=caps)
        padded = {k: max(int(v), 2) for k, v in caps.items()}
        lengths, idx, frac, b, pos, kind, creature, src, action, counts, valid, mix, units = fn(obs, padded)
        # The types in the order the flat arrays hold them: the featurizer's own (its `idx` dict's,
        # kept by the compiled function's output), whatever the order of ``caps``. The deck evaluator's units
        # (`gauntlet.AUX`) are no token type: their padded slots stay (invalid, they add nothing).
        names = list(idx)
        tcaps = XA.without(G.without_aux(caps))
        if set(names) != set(self.featurizer.fixed_types) | set(tcaps):
            raise RuntimeError(f"the featurizer's token types {names} are not {self.featurizer.fixed_types + list(tcaps)}")
        sizes = [idx[n].shape[0] for n in names]
        flat = (b, pos, kind, creature, src, action)
        if padded != caps:  # the extra slots of the types with fewer than 2 tokens, cut
            keep = [(start, caps.get(n, size)) for n, start, size in zip(names, _starts(sizes), sizes)]
            flat = tuple(torch.cat([t[s : s + k] for s, k in keep]) for t in flat)
            for n in tcaps:
                if padded[n] != caps[n]:
                    idx[n], valid[n] = idx[n][: caps[n]], valid[n][: caps[n]]
                    if n in frac:
                        frac[n] = frac[n][: caps[n]]
                    if n in mix:
                        mix[n] = tuple(t[: caps[n]] for t in mix[n])
            sizes = [idx[n].shape[0] for n in names]
        slices = {n: slice(s, s + k) for n, s, k in zip(names, _starts(sizes), sizes)}
        b, pos, kind, creature, src, action = flat
        if units is not None and padded.get("ACTION") != caps.get("ACTION"):  # the ACTION slots were cut: their units too
            units = {**units, "act_unit": units["act_unit"][: caps["ACTION"]]}
        # The dicts in the eager featurizer's order (the types').
        return Bags(batch=obs["mask"].shape[0], length=-1, lengths=lengths, slices=slices, idx={n: idx[n] for n in names},
                    frac={n: frac[n] for n in names if n in frac}, b=b, pos=pos, kind=kind, creature=creature, src=src, action=action,
                    counts={n: counts[n] for n in names}, valid={n: valid[n] for n in names if n in valid}, mix=dict(mix),
                    gauntlet=units)

    @property
    def split_routing(self) -> bool:
        """Whether a routed pass splits the batch into its stacks' sub-batches (module docs): ``stacks="two"`` (two
        trunks), or ``"shared"`` with the W tower (`WTower`: it runs on the macro rows alone) or the V tower (on the combat
        rows alone). Else one pass serves every row and the critics are routed after it (`route`)."""
        return self.stacks == "two" or self.w_tower is not None or self.v_tower is not None

    def stack_of(self, which: str | None) -> tuple[Trunk, nn.Module, nn.Module]:
        """The modules of one stack: ``(trunk, policy matrix, critic)``. ``which`` None is the one
        stack of ``stacks="one"`` and ``"shared"`` (whose critics `values` pairs); under ``"two"``
        "combat" (``trunk``, ``w_pi``, ``v``) or "macro" (``trunk_m``, ``w_pi_m``, ``w``); under
        ``"shared"`` with the W tower or the V tower (`split_routing`) "combat" (``trunk``, ``w_pi``, ``v``: the V tower
        before it where the network has one) or "macro" (``trunk``, ``w_pi``, ``w``: the W tower before it where the network
        has one; `_stack_heads`, `_jagged`)."""
        if which is None:
            if self.stacks == "two":
                raise ValueError("stacks='two' has two stacks: name combat or macro")
            if self.w_tower is not None:
                raise ValueError("the W tower runs on the macro stack's rows alone: name combat or macro")
            if self.v_tower is not None:
                raise ValueError("the V tower runs on the combat stack's rows alone: name combat or macro")
            return self.trunk, self.w_pi, self.v
        if not self.split_routing:
            raise ValueError(f"stacks={self.stacks!r} has one trunk: no stack to pick")
        if which == "combat":
            return self.trunk, self.w_pi, self.v
        if which == "macro":
            return (self.trunk_m, self.w_pi_m, self.w) if self.stacks == "two" else (self.trunk, self.w_pi, self.w)
        raise ValueError(f"stack must be combat or macro, not {which!r}")

    def _trunks(self, which: str | None) -> tuple:
        """A stack's trunk as called: ``(the padded pass, the jagged pass)``, the compiled twins
        after `compile_trunk` (`stack_of` has the modules); inside `eager_padded` the eager modules."""
        if which == "macro" and self.stacks == "two":
            return (self.trunk_m, self.trunk_m.forward_jagged) if self._eager_padded else (self._trunk_m, self._trunk_m_jagged)
        if self._eager_padded:
            return self.trunk, self.trunk.forward_jagged
        return self._trunk, self._trunk_jagged

    def _tower(self, which: str = "macro"):
        """A tower's padded pass as called (``which`` "macro": the W tower, "combat": the V tower): the compiled twin after
        `compile_trunk`, the module inside `eager_padded`."""
        if which == "combat":
            return self.v_tower if self._eager_padded else self._v_tower
        return self.w_tower if self._eager_padded else self._w_tower

    def _tower_jagged(self, which: str, compiled: bool):
        """A tower's jagged pass (``which`` as `_tower`'s): the compiled twin (``compiled``: an eager pass after `compile_trunk`)
        or the module's (inlined by the compiled whole pass)."""
        if which == "combat":
            return self._v_tower_jagged if compiled else self.v_tower.forward_jagged
        return self._w_tower_jagged if compiled else self.w_tower.forward_jagged

    @contextlib.contextmanager
    def eager_padded(self):
        """Inside, every pass takes the padded path through the eager trunk and tower whatever the layout (`use_layout`)
        and whether gradients are on: the option advantage head's callers on a jagged-layout agent (the trainer's auxiliary
        phase and its in-run advantage modes; module docs "The advantage head"). No graph is replayed or captured, nothing
        is compiled; the pair call's outputs are the padded eager pass's (the graphs' to float reassociation)."""
        old = self._eager_padded
        object.__setattr__(self, "_eager_padded", True)
        try:
            yield
        finally:
            object.__setattr__(self, "_eager_padded", old)

    @contextlib.contextmanager
    def a_only(self):
        """The advantage head's training pass (module docs "The advantage head"; the trainer's ``--a-train 1``): inside,
        `forward` takes `eager_padded`'s path and runs the featurizer, the encoder, the trunk, the W tower, the policy and
        the critics under ``torch.no_grad()``; the head alone reads its inputs (the trunk's outputs, the tower's VALUE
        output) as leaves and builds a graph, so a loss on ``A`` reaches ``a_head.*`` and no other parameter (their
        ``grad`` stays None). The logits and values come back without gradients. ValueError without the head."""
        if self.a_head is None:
            raise ValueError("a_only(): this agent has no advantage head (a_head 0)")
        old = self._a_only
        object.__setattr__(self, "_a_only", True)
        try:
            with self.eager_padded():
                yield
        finally:
            object.__setattr__(self, "_a_only", old)

    def _towered(self, which: str | None) -> bool:
        """Whether a pass of stack ``which`` reads its critic through a tower (``stacks="shared"``: W through the W tower on
        the macro stack, ``w_tower``; V through the V tower on the combat stack, ``v_tower``)."""
        return (which == "macro" and self.w_tower is not None) or (which == "combat" and self.v_tower is not None)

    # ---- the W tower's own inputs (module docs "The W tower's own inputs") ------------------------
    def w_inputs_of(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        """The batch's per-sample inputs of the W tower (`WInputs.rows`: ``wx``), or None without them (``w_boss`` and
        ``w_map`` 0, or no W tower): what the padded passes carry to the tower's input (`_stack_heads`); the jagged pass
        computes its own inside (`_jagged`)."""
        ins = None if self.w_tower is None else self.w_tower.inputs
        return None if ins is None else ins.rows(self.featurizer, obs)

    def _w_inputs_padded(self, t: Tokens, wx: dict[str, torch.Tensor] | None) -> torch.Tensor | None:
        """The tower's input additions ``[B, L, d]`` of the padded tokens ``t`` (`WInputs.add_padded`), or None without them."""
        if wx is None:
            return None
        return self.w_tower.inputs.add_padded(wx, t.kind, t.src, t.action)

    # ---- the WhatIf tokens (module docs "The WhatIf tokens") ------------------------------------
    def wi_tokens(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        """The batch's WhatIf slots from ``obs`` (`WI_KEYS`, each ``[B, WI_SLOTS, ...]``), or None: ``wi`` 0, or no key in
        ``obs`` (no tokens). Some keys but not all: a ValueError (a half-shipped batch)."""
        have = [k for k in WI_KEYS if k in obs]
        if self.wi is None or not have:
            return None
        if len(have) != len(WI_KEYS):
            raise ValueError(f"the WhatIf tokens need every key of {WI_KEYS}: the obs has {have}")
        B = obs["mask"].shape[0]
        for k in WI_KEYS:
            x = obs[k]
            want = (B, WI_SLOTS, WI_BINS) if k == "wi_hist" else (B, WI_SLOTS)
            if tuple(x.shape) != want:
                raise ValueError(f"{k} is {tuple(x.shape)}, not {want}")
        return {k: obs[k] for k in WI_KEYS}

    def _refuse_wi(self, obs: dict[str, torch.Tensor]) -> None:
        """A jagged pass (`forward_jagged`, the graphs, the folded W) with the WhatIf keys in ``obs``: NotImplementedError
        (the tokens run in the padded pass alone). Without the keys a ``wi`` agent runs the flag-off model's pass."""
        if self.wi is not None and any(k in obs for k in WI_KEYS):
            raise NotImplementedError("the WhatIf tokens (wi 1) run in the padded layout alone (use_layout('padded'), or "
                                      "eager_padded()): the jagged passes, the graphs and the compiled whole pass take no "
                                      "wi_* keys (encoding.model's module docs \"The WhatIf tokens\")")

    def _wi_encounters(self) -> torch.Tensor:
        """The encounter table's vectors ``[E, d]`` in the featurizer's coding (`Featurizer._encounters`: row ``e`` is code
        ``e`` = vocab id + 1, its ``E_encounter`` row plus its monsters' ``E_monster`` rows, weighted; row 0 zero), over
        `TokenEncoder.weight` (the cached matrix without gradients, the live one with)."""
        rows, ew = self.featurizer._encounters()
        w = self.encoder.weight()
        return F.embedding_bag(rows, w, mode="sum", per_sample_weights=ew.to(w.dtype))

    def _wi_extend(self, x: torch.Tensor, rel: tuple, wi: dict[str, torch.Tensor]) -> tuple[torch.Tensor, tuple]:
        """The W tower's input ``x [B, L, d]`` (the trunk's outputs) with the samples' live WhatIf slots appended (module
        docs "The WhatIf tokens"): a slot is live where ``wi_n > 0``; the live slots are compacted to the front and cut at the
        batch's largest live count E (one host sync), their vectors `WhatIf`'s (the padding slots zero), so ``[B, L + E, d]``;
        the relations ``rel`` (`relations`) grow by E zero rows and columns and the key bias by E entries, -inf where the slot
        is padding. E 0 (no live slot in the batch): ``x`` and ``rel`` as given, so the tower's pass is the flag-off one."""
        hist, enc, etype, var, n = (wi[k] for k in WI_KEYS)
        live = n > 0
        n_live = live.sum(1)
        E = int(n_live.max()) if n.shape[0] else 0
        if E == 0:
            return x, rel
        B, L, d = x.shape
        perm = torch.sort((~live).to(torch.int8), dim=1, stable=True).indices[:, :E]  # the live slots first, in order
        g = lambda t: t.gather(1, perm)  # noqa: E731
        on = torch.arange(E, device=x.device)[None, :] < n_live[:, None]  # [B, E]
        table = self._wi_encounters()
        code = g(enc).long().clamp(0, table.shape[0] - 1)
        enc_vec = table.index_select(0, code.reshape(-1)).view(B, E, d)
        vec = self.wi(hist.gather(1, perm[:, :, None].expand(-1, -1, hist.shape[-1])), g(var), g(n), g(etype), enc_vec)
        vec = vec.masked_fill(~on[:, :, None], 0.0).to(x.dtype)
        same, src, sib, key_bias = rel
        grow = lambda m: F.pad(m, (0, E, 0, E))  # noqa: E731  (zero relations for and with the new positions)
        kb = torch.zeros(B, 1, 1, E, dtype=key_bias.dtype, device=x.device).masked_fill(~on[:, None, None, :], float("-inf"))
        return torch.cat([x, vec], 1), (grow(same), grow(src), grow(sib), torch.cat([key_bias, kb], -1))

    def use_layout(self, layout: str = "jagged", graph_batch: int = 4096, train: str | None = None, **kwargs) -> None:
        """The forward pass's layout (``layout`` attribute): "padded" (as before) or "jagged"
        (`jagged`: one host sync per call; inference passes of up to ``graph_batch`` samples on
        CUDA replayed as CUDA graphs, `graphs.StaticRunner`, 0: none); ``train``: the layout of
        the passes with gradients (``train_layout``; ``layout`` when None; padded under ``amp``).
        The jagged layout's outputs equal the
        padded layout's up to float reassociation (tests/test_jagged.py). FlexAttention needs the
        compiled trunk (`compile_trunk`) on CUDA to be fast; uncompiled it is a reference
        implementation for small batches (tests, the CPU)."""
        train = layout if train is None else train
        for name, v in (("layout", layout), ("train", train)):
            if v not in ("padded", "jagged"):
                raise ValueError(f"{name} must be padded or jagged, not {v!r}")
        from .graphs import StaticRunner

        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "train_layout", train)
        runner = StaticRunner(self, graph_batch, **kwargs) if "jagged" in (layout, train) else None
        object.__setattr__(self, "static", runner)

    def _apply(self, fn, *args, **kwargs):
        if getattr(self, "static", None) is not None:
            self.static.reset()  # the graphs read the old tensors
        if getattr(self, "gauntlet", None) is not None:  # the frozen evaluator (unregistered) moves with the agent
            self.gauntlet._apply(fn, *args, **kwargs)
        if getattr(self, "xattn_net", None) is not None:  # likewise the cross-attention's
            self.xattn_net._apply(fn, *args, **kwargs)
        return super()._apply(fn, *args, **kwargs)

    def tokens(self, obs: dict[str, torch.Tensor]) -> Tokens:
        bags = self.featurizer(obs)
        # For the trainer's sequence-length diagnostics: tokens per sample, in all and per type.
        self.last_lengths, self.last_counts = bags.lengths, bags.counts
        return self.encoder(bags, self.pad_multiple)

    def _critic(self, head: nn.Module, rv: torch.Tensor, kind: torch.Tensor | None) -> torch.Tensor:
        """One critic's output ``[B]`` from the VALUE readout ``rv [B, d]``: its one head, or
        (``value_heads="kind"``) the head of each sample's decision kind ``kind [B]``. Under ``value_dist`` (HL-Gauss) an
        HL critic's (``value_dist.has``) M logits, reduced to their expectation over the critic's bin centres
        (`valuedist.expectation`), or returned as they are, ``[B, M]``, inside `value_logits`; a scalar critic beside an
        HL one returns its one number as before, and inside `value_logits` that number at every one of the M columns
        (``[B, M]``, a broadcast view: every routed pass, scatter and assembly then carries one width, and a loss reads
        column 0 at that critic's rows)."""
        v = head(rv)
        if self.value_dist is not None and self.value_dist.has("w" if head is self.w else "v"):
            return self._dist_critic(head, v, kind)
        if self.value_heads == "shared":
            v = v.squeeze(-1)
        else:
            if kind is None:
                raise ValueError("value_heads='kind' needs each sample's decision kind")
            v = v.gather(1, kind.clamp(0, VALUE_HEADS - 1)[:, None]).squeeze(-1)
        if self._value_logits:  # (a scalar critic beside an HL one: `value_logits` is the HL head's context alone)
            return v[:, None].expand(-1, self.value_dist.bins)
        return v

    def _dist_critic(self, head: nn.Module, v: torch.Tensor, kind: torch.Tensor | None) -> torch.Tensor:
        """`_critic` under ``value_dist``: ``v [B, K x M]`` the head's logits (K kinds, or 1), the sample's kind's M of them
        ``[B, M]``, then their expectation ``[B]`` on the critic's support (``value_centres`` row 0 for ``v``, 1 for ``w``),
        or the logits themselves inside `value_logits`."""
        m = self.value_dist.bins
        lg = v.view(v.shape[0], -1, m)
        if self.value_heads == "shared":
            lg = lg[:, 0]
        else:
            if kind is None:
                raise ValueError("value_heads='kind' needs each sample's decision kind")
            idx = kind.clamp(0, VALUE_HEADS - 1)[:, None, None].expand(-1, 1, m)
            lg = lg.gather(1, idx).squeeze(1)
        if self._value_logits:
            return lg
        return valuedist.expectation(lg, self.value_centres[1 if head is self.w else 0])

    @contextlib.contextmanager
    def value_logits(self):
        """Inside, every HL critic returns its M logits ``[B, M]`` in place of the expectation (``value_dist`` alone): the
        trainer's learner passes, whose loss is the cross-entropy on the logits (`valuedist.critic_ce`); a scalar critic
        beside an HL one (``value_dist.critics`` ``v`` or ``w``) returns its number at every column, ``[B, M]`` too
        (`_critic`). The routing carries the extra dimension (`route`, the sub-batch scatters, `graphs.StaticRunner`'s
        exact passes; its graphs are not replayed inside). Meant for passes with gradients; the graphs and every other
        pass return the expectation (and a scalar critic's number)."""
        if self.value_dist is None:
            raise ValueError("value_logits() needs the HL-Gauss value head (--value-dist hlgauss)")
        old = self._value_logits
        object.__setattr__(self, "_value_logits", True)
        try:
            yield
        finally:
            object.__setattr__(self, "_value_logits", old)

    def _value_zeros(self, ref: torch.Tensor, n: int) -> torch.Tensor:
        """Zeros shaped as ``n`` rows of a critic's output: ``[n]``, or ``[n, M]`` inside `value_logits`."""
        if self._value_logits:
            return ref.new_zeros(n, self.value_dist.bins)
        return ref.new_zeros(n)

    def values(self, rv: torch.Tensor, kind: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(V, W)`` ``[B]`` each: ``v``'s output and, under ``stacks="shared"``, ``w``'s (else
        None), from the one VALUE readout ``rv`` (``"one"`` and ``"shared"``: under ``"two"`` each
        stack's readout feeds its own critic alone, `stack_of`; with the W tower W reads the tower's, with the V tower V
        the V tower's, so the passes split by stack and never come here: refused)."""
        if self.w_tower is not None or self.v_tower is not None:
            raise ValueError("with a tower its critic reads the tower's output: a pass names its stack (split_routing)")
        return self._critic(self.v, rv, kind), (self._critic(self.w, rv, kind) if self.stacks == "shared" else None)

    def check_adv(self, adv: bool, jagged: bool = False, adv_rows: torch.Tensor | None = None) -> None:
        """Refuses ``adv=True`` (a pass that returns the advantage head's output too) on an agent without the head, and
        (NotImplementedError) in the jagged layout (``jagged``: `forward_jagged`, the graphed runner) for the option
        architecture, whose head runs in the padded eager pass alone (module docs "The advantage head"); ``adv_rows``
        without ``adv``, or not a bool row mask."""
        if adv_rows is not None and (not adv or adv_rows.dtype != torch.bool or adv_rows.dim() != 1):
            raise ValueError("adv_rows is a bool row mask [B] beside adv=True (the rows whose A the option head computes)")
        if adv and self.a_head is None:
            raise ValueError("adv=True: this agent has no advantage head (a_head 0; module docs \"The advantage head\")")
        if adv and jagged and self.a_arch == "option":
            raise NotImplementedError("adv=True with the option advantage head (a_arch='option'): it runs in the padded eager "
                                      "pass alone (use_layout('padded'): eval.py, critic_rows and distill_train with --compile 0), "
                                      "never in the jagged layout, the compiled pass or the graphs")

    def _advantages(self, a: torch.Tensor, rv: torch.Tensor, kind: torch.Tensor | None) -> torch.Tensor:
        """The advantage head's output ``[N]`` at N action tokens (module docs "The advantage head"): ``a [N, d]`` the
        tokens' trunk outputs, ``rv [N, d]`` their samples' VALUE readouts (the trunk's: the W tower's never), ``kind
        [N]`` their samples' decision kinds (``value_heads="kind"``: the output of each sample's kind; None under
        ``"shared"``, the one output)."""
        h = self.a_head(torch.cat([a, rv], -1))
        if self.value_heads == "shared":
            return h.squeeze(-1)
        if kind is None:
            raise ValueError("value_heads='kind' needs each sample's decision kind (the advantage head's per-kind outputs)")
        return h.gather(1, kind.clamp(0, VALUE_HEADS - 1)[:, None]).squeeze(-1)

    def check_stack(self, stack: str | None) -> None:
        """Refuses a ``stack`` this agent cannot serve (module docs): anything but None, "macro"
        or "combat", and anything but None under ``stacks="one"``."""
        if stack is None:
            return
        if stack not in STACK_MODES:
            raise ValueError(f"stack must be None, macro or combat, not {stack!r}")
        if self.stacks == "one":
            raise ValueError(f"stacks='one' has one stack: stack must be None, not {stack!r}")

    def route(self, v: torch.Tensor, w: torch.Tensor | None, turn: torch.Tensor | None, stack: str | None) -> torch.Tensor:
        """The value `forward` returns, from the critics' outputs (`values`; module docs): ``v``
        under ``stacks="one"`` (``w`` None, ``stack`` None); under ``"shared"`` ``w`` at every row
        with ``stack="macro"``, ``v`` with ``"combat"``, and with None each row's own stack's: ``v``
        where ``turn > 0`` (``scalars.turn``: the row is in combat), ``w`` elsewhere. Under
        ``"two"`` a pass is one stack's (``w`` None): its value as it is (the routing happened
        before the trunk, by sub-batch)."""
        self.check_stack(stack)
        if w is None or stack == "combat":
            return v
        if stack == "macro":
            return w
        on = turn > 0
        return torch.where(on if v.dim() == 1 else on[:, None], v, w)  # (inside `value_logits` [B, M])

    def value(self, rv: torch.Tensor, kind: torch.Tensor | None, turn: torch.Tensor | None = None, stack: str | None = None) -> torch.Tensor:
        """``V = v(R_V)`` ``[B]`` (the one head, or (``value_heads="kind"``) the head of each
        sample's decision kind ``kind [B]``), routed against ``w``'s under ``stacks="shared"``
        (`route`: ``turn`` is each sample's ``scalars.turn``)."""
        return self.route(*self.values(rv, kind), turn, stack)

    def kinds(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Each sample's ``scalars.decision_kind`` ``[B]`` (long)."""
        return obs["scalars"][:, self.col_kind].long()

    def turns(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Each sample's ``scalars.turn`` ``[B]``: above 0 in combat, 0 out of it (`route`)."""
        return obs["scalars"][:, self.col_turn]

    def groups(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """``policy_heads="kind3"``: each sample's group ``[B]`` (long, an index of
        `POLICY_GROUPS`): 0 in combat (``scalars.turn > 0``), else its kind's
        (`OUT_OF_COMBAT_GROUP`)."""
        s = obs["scalars"]
        out = self.kind_group.index_select(0, s[:, self.col_kind].long().clamp(0, self.kind_group.shape[0] - 1))
        return torch.where(s[:, self.col_turn] > 0, torch.zeros_like(out), out)

    def policy(self, a: torch.Tensor, b: torch.Tensor, group: torch.Tensor | None, w_pi: nn.Module | None = None) -> torch.Tensor:
        """``W_pi A_q`` for the action tokens' outputs ``a [N, d]`` of samples ``b [N]``: the one
        matrix, or (``policy_heads="kind3"``) the matrix of each sample's group ``group [B]``;
        ``w_pi`` the stack's matrix (`stack_of`; the combat stack's ``w_pi`` by default)."""
        w_pi = self.w_pi if w_pi is None else w_pi
        if self.policy_heads == "shared":
            return w_pi(a)
        if group is None:
            raise ValueError("policy_heads='kind3' needs each sample's group")
        return w_pi(a, group.index_select(0, b))

    def split_rows(self, turn: torch.Tensor, n_combat: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``stacks="two"``'s routing: ``(combat rows, macro rows)`` (long, each in batch order) of
        the samples whose ``scalars.turn`` is ``turn [B]``. With ``n_combat`` (the count of
        ``turn > 0``, read on the host by the caller's own sync) no host sync: a stable sort of the
        flags, sliced; without it the count is read here (one sync)."""
        on = turn > 0
        if n_combat is None:
            n_combat = int(on.sum())
        order = torch.sort((~on).to(torch.int32), stable=True).indices
        return order[:n_combat], order[n_combat:]

    def heads(
        self, t: Tokens, kind: torch.Tensor | None = None, group: torch.Tensor | None = None, turn: torch.Tensor | None = None,
        stack: str | None = None, sink: list | None = None, rows: torch.Tensor | None = None, adv: bool = False,
        adv_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Trunk and heads over tokens in any order (spec §1): ``L_q = <W_pi A_q, R> / sqrt(d)``
        over the action tokens, scattered to their action indices; ``V = v(R_V)`` (`value`;
        ``kind`` is each sample's decision kind, needed by the per-kind heads; ``group`` each
        sample's group, needed by the per-group policy matrices: `policy`; ``turn`` each sample's
        ``scalars.turn`` and ``stack`` the stack asked for, both for the two stacks' routing:
        `route`, or under ``stacks="two"`` the split of the batch by stack: `_routed_heads`). ``sink`` (``--xattn``'s
        padded pass, `_xattn_padded`): a list that receives each trunk pass's ``(rows, outputs, tokens)``, ``rows`` the
        batch's rows the tokens' samples are. ``(logits, value)``, and with ``adv`` the advantage head's ``A [B, 256]``
        third (module docs "The advantage head"; ``adv_rows`` as `forward`'s)."""
        self.check_adv(adv, adv_rows=adv_rows)
        out = self._heads(t, kind, group, turn, stack, sink, rows, adv, adv_rows)
        return out if adv else out[:2]

    def _heads(
        self, t: Tokens, kind: torch.Tensor | None = None, group: torch.Tensor | None = None, turn: torch.Tensor | None = None,
        stack: str | None = None, sink: list | None = None, rows: torch.Tensor | None = None, adv: bool = False,
        adv_rows: torch.Tensor | None = None, wi: dict[str, torch.Tensor] | None = None, wx: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`heads` as ``(logits, value, A)``, ``A`` None without the advantage head (and under ``a_arch="option"`` without
        ``adv``: that head runs only when its output is asked for; ``adv_rows``: `forward`'s). ``wi``: the batch's WhatIf
        slots (`wi_tokens`), the W tower's extra input (module docs "The WhatIf tokens"); None: none. ``wx``: the W tower's
        own inputs (`w_inputs_of`; module docs "The W tower's own inputs"); None: none."""
        if self.split_routing:
            if stack is not None:
                return self._stack_heads(stack, t, kind, group, sink=sink, rows=rows, adv=adv, adv_rows=adv_rows, wi=wi, wx=wx)
            return self._routed_heads(t, kind, group, turn, sink, rows, adv, adv_rows, wi, wx)
        return self._stack_heads(None, t, kind, group, turn, stack, sink, rows, adv, adv_rows)

    def _stack_heads(
        self, which: str | None, t: Tokens, kind: torch.Tensor | None, group: torch.Tensor | None,
        turn: torch.Tensor | None = None, stack: str | None = None, sink: list | None = None, rows: torch.Tensor | None = None,
        adv: bool = False, adv_rows: torch.Tensor | None = None, wi: dict[str, torch.Tensor] | None = None,
        wx: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`heads` through one stack (`stack_of`): every sample of ``t`` through its trunk, policy
        matrix and critic (under ``"one"`` and ``"shared"`` the one trunk, the value routed between
        the critics: `value`; with the W tower the macro stack's critic reads the tower's output, `_towered`), and the
        advantage head over the stack's trunk outputs (`_advantages`, or `OptionAHead` under ``a_arch="option"`` with
        ``adv`` alone, at the samples of ``adv_rows`` alone when given; None without it). The option head's W tower token
        runs the tower at any stack (the combat stack's rows too: A is one function of the state whichever stack is
        asked; where W does not read it, without gradients and on the ``adv_rows`` samples alone). ``wi``: the samples'
        WhatIf slots (`wi_tokens`), appended to the tower's input where W reads it (`_wi_extend`; module docs "The WhatIf
        tokens"); the tower's output is read at the samples' own positions. ``wx``: the W tower's own inputs (`w_inputs_of`),
        added to the tower's input wherever the W tower runs (where W reads it, and the option head's tower token: one
        function of the state at every stack; module docs "The W tower's own inputs")."""
        _, w_pi, critic = self.stack_of(which)
        rel = relations(t)
        tw = None
        add = self._w_inputs_padded(t, wx)  # the W tower's own inputs at the tokens' positions (None: none)
        option = self.a_head is not None and self.a_arch == "option" and adv  # the option head runs only when asked for
        tower_a = option and self.a_head.tower_token
        # (`a_only`: the trunk, the tower, the policy and the critics without gradients; the head alone builds a graph)
        a_only = self._a_only
        with torch.autocast(t.x.device.type, dtype=torch.bfloat16, enabled=self.amp), torch.set_grad_enabled(torch.is_grad_enabled() and not a_only):
            out = self._trunks(which)[0](t.x, *rel)
            if self._towered(which):  # the stack's tower over the trunk's outputs (module docs "The W tower", "The V tower")
                macro = which == "macro"
                x_t, rel_t = out.detach() if macro and self.w_tower_detach else out, rel
                if macro and add is not None:  # the W tower's own inputs (module docs "The W tower's own inputs")
                    x_t = x_t + add.to(x_t.dtype)
                if macro and wi is not None and self.wi is not None:  # the WhatIf tokens after the trunk's outputs (W's alone)
                    x_t, rel_t = self._wi_extend(x_t, rel, wi)
                tw = self._tower(which)(x_t, *rel_t)[:, : out.shape[1]]  # (the appended positions dropped)
            elif tower_a:  # the option head's tower token alone: no gradient (detached), the samples asked for alone
                with torch.no_grad():
                    x_t = out if add is None else out + add.to(out.dtype)  # (the tower's own inputs here too)
                    if adv_rows is None:
                        tw = self._tower()(x_t, *rel)
                    else:
                        sel = adv_rows.nonzero().flatten()
                        tw = torch.zeros_like(out)
                        if sel.numel():
                            tw_s = self._tower()(x_t.index_select(0, sel), *(r.index_select(0, sel) for r in rel))
                            tw = tw.index_copy(0, sel, tw_s.to(out.dtype))
        if out.dtype in (torch.bfloat16, torch.float16):
            out = out.float()
        if sink is not None:
            sink.append((rows, out, t))
        B, L, d = out.shape
        flat = out.reshape(B * L, d)
        first = torch.arange(B, device=out.device) * L  # each sample's first position in `flat`
        at = lambda kind, x=flat: x.index_select(0, first + (t.kind == TYPE[kind]).long().argmax(1))  # noqa: E731
        r = at("GLOBAL")
        rv = at("VALUE") if self.cfg.value_token else r
        rv_trunk = rv  # the advantage head's (the trunk's VALUE output, whatever W reads)
        tw_v = None  # the W tower's output at the token W reads (the option head's tower token)
        if tw is not None:  # (float32 out of amp, as the trunk's)
            tw = tw.float() if tw.dtype in (torch.bfloat16, torch.float16) else tw
            tw_v = at("VALUE" if self.cfg.value_token else "GLOBAL", tw.reshape(B * L, d))
        if self._towered(which):  # the critic's readout: the tower's output at the VALUE token
            rv = tw_v
        b, p = (t.action >= 0).nonzero(as_tuple=True)
        a = flat.index_select(0, b * L + p)  # the action tokens' outputs
        with torch.set_grad_enabled(torch.is_grad_enabled() and not a_only):
            lq = (self.policy(a, b, group, w_pi) * r.index_select(0, b)).sum(-1) / math.sqrt(self.d)
            logits = out.new_zeros(B, ACTIONS)
            logits[b, t.action[b, p]] = lq
            value = self._critic(critic, rv, kind) if which is not None else self.value(rv, kind, turn, stack)
        ad = None
        if self.a_head is not None and self.a_arch == "mlp":  # (module docs "The advantage head"): at each action index as the logits
            ad = out.new_zeros(B, ACTIONS)
            ad[b, t.action[b, p]] = self._advantages(a, rv_trunk.index_select(0, b), None if kind is None else kind.index_select(0, b))
        elif option:  # the option architecture (`OptionAHead`): over the trunk's outputs, the tower's VALUE output a token
            # (detached: A never trains the W tower, nor the trunk through it)
            ad = out.new_zeros(B, ACTIONS)
            ad[b, t.action[b, p]] = self.a_head(out, t, b, p, kind, tw_v.detach() if tower_a else None, self.amp, adv_rows)
        return logits, value, ad

    def _routed_heads(
        self, t: Tokens, kind: torch.Tensor | None, group: torch.Tensor | None, turn: torch.Tensor, sink: list | None = None,
        rows: torch.Tensor | None = None, adv: bool = False, adv_rows: torch.Tensor | None = None,
        wi: dict[str, torch.Tensor] | None = None, wx: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`heads` under ``stacks="two"`` with no stack named: the samples in combat (``turn > 0``)
        through the combat stack, the others through the macro stack, each sub-batch at the
        batch's padded length (`Tokens.rows`: a sample's trunk input is what the one-trunk model
        would give it), the outputs scattered back to row order. Neither trunk runs on a sample
        of the other stack; one host sync per call, the combat count (`split_rows`; the padded
        layout's shapes follow the data anyway). ``wi``: the batch's WhatIf slots, the macro sub-batch's go with it; ``wx``:
        the W tower's own inputs, each sub-batch's rows of them."""
        B = t.x.shape[0]
        logits = t.x.new_zeros(B, ACTIONS)
        value = self._value_zeros(t.x, B)
        out_a = t.x.new_zeros(B, ACTIONS) if self.a_head is not None and (self.a_arch == "mlp" or adv) else None
        sel_c, sel_m = self.split_rows(turn)
        for which, sel in (("combat", sel_c), ("macro", sel_m)):
            if sel.numel() == 0:
                continue
            if sel.numel() == B:
                return self._stack_heads(which, t, kind, group, sink=sink, rows=rows, adv=adv, adv_rows=adv_rows, wi=wi, wx=wx)
            lg, v, ad = self._stack_heads(which, t.rows(sel), None if kind is None else kind.index_select(0, sel),
                                          None if group is None else group.index_select(0, sel), sink=sink,
                                          rows=None if rows is None else rows.index_select(0, sel), adv=adv,
                                          adv_rows=None if adv_rows is None else adv_rows.index_select(0, sel),
                                          wi=None if wi is None else {k: x.index_select(0, sel) for k, x in wi.items()},
                                          wx=None if wx is None else {k: x.index_select(0, sel) for k, x in wx.items()})
            logits = logits.index_copy(0, sel, lg)
            value = value.index_copy(0, sel, v)
            if out_a is not None:
                out_a = out_a.index_copy(0, sel, ad)
        return logits, value, out_a

    def forward_jagged(
        self, obs: dict[str, torch.Tensor], caps: dict[str, int], total: int, dedup: bool = False, stack: str | None = None,
        split=None, ew: torch.Tensor | None = None, w_rows: torch.Tensor | None = None, adv: bool = False, max_docs: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """The forward pass in the jagged layout (`jagged`): ``caps[t]`` slots for each variable
        token type (at least the batch's tokens of that type), ``total`` tokens in the sequence (at
        least the batch's, a multiple of `jagged.BLOCK`). No shape depends on the data and nothing
        syncs with the host, except ``dedup`` (each distinct bag embedded once, as the padded
        layout does; only when every slot is a token). With `compile_trunk` the whole pass is one
        compiled function (dynamic shapes; the slot counts are symbolic), else eager. ``stack``:
        the two stacks' routing (`route`), outside the compiled function.

        Under ``stacks="two"`` with no stack named the batch is split by ``scalars.turn`` and each
        sub-batch runs its own stack as its own packed sequence (`jagged_heads` with the stack),
        the outputs scattered back: ``split`` is the runner's ``(combat rows, macro rows, the
        combat sub-batch's caps and total, the macro's)`` read in its one sync
        (`graphs.StaticRunner.split`), else it is computed here with two host syncs (the combat
        count, then both sub-batches' token counts: `split_jagged`). ``caps`` and ``total`` are
        then the whole batch's and unused. ``ew``: the embedding weight (`TokenEncoder.weight`),
        else computed here, once per call (with gradients its assembly is about 200 kernels and
        their backward: the runner computes it once per routed call and passes it).

        ``w_rows`` (``stacks="shared"`` alone, `forward_with_w`): also returns the macro critic's
        value at those rows, read from the same pass: ``(logits, value, W [len(w_rows)])``. (Under
        ``"two"`` and with the W tower the runner folds the rows into the macro sub-batch: `graphs.StaticRunner`.)

        With the W tower (`split_routing`) a routed pass splits as under ``"two"``: the combat sub-batch through the trunk,
        the policy and ``v``, the macro sub-batch through the same trunk and policy, the tower and ``w``; with the V tower the
        combat sub-batch runs it before ``v`` (module docs "The V tower").

        ``adv`` (module docs "The advantage head"): the advantage head's ``A [B, 256]`` third, scattered by the split as
        the logits are; not with ``w_rows``; NotImplementedError under ``a_arch="option"`` (the padded pass alone).
        An obs with the WhatIf keys (`WI_KEYS`) is refused (NotImplementedError: the padded pass alone, module docs "The
        WhatIf tokens"); without them a ``wi`` agent runs as the flag-off model.

        ``max_docs``: the batch's documents (its rows plus its padding tokens, each its own document: ``B + total - the real
        tokens``) when the caller knows them without a sync (the runner's exact passes, `graphs.StaticRunner`): under the fused
        attention (`use_kernels`' ``block``) the trunk then builds the documents' tiles (`fused_attn.doc_tiles`, the kernel's
        fast walk); None (the graphed passes, whose padding varies between replays of one key; a caller without the count): the
        kernel's walk over the block ranges, the same numerics class (`blocks_jagged`). Under "torch" unread. With a split
        (routed by sub-batch) it names the whole batch's and is dropped (each sub-batch's padding differs)."""
        self.check_adv(adv, jagged=True)
        self._refuse_wi(obs)
        if w_rows is not None:
            if adv:
                raise ValueError("forward_jagged's w_rows (the learner's x0 rows) returns no advantages")
            if self.stacks != "shared" or stack is not None:
                raise ValueError("forward_jagged's w_rows reads W from the one pass of stacks='shared' (routed)")
            if self.split_routing:
                raise ValueError("forward_jagged's w_rows: with a tower the runner folds the rows into the macro sub-batch "
                                 "(graphs.StaticRunner)")
            logits, v, w, _ = self.jagged_heads(obs, caps, total, dedup, None, ew)
            return logits, self.route(v, w, self.turns(obs), None), w.index_select(0, w_rows)
        if ew is None:
            ew = self.encoder.weight()
        if self.split_routing and stack is None:
            sel_c, sel_m, caps_c, total_c, caps_m, total_m = self.split_jagged(obs) if split is None else split
            B = obs["mask"].shape[0]
            logits = value = advs = None
            lengths = obs["mask"].new_zeros(B, dtype=torch.long)
            counts: dict[str, torch.Tensor] = {}
            for which, sel, sub_caps, sub_total in (("combat", sel_c, caps_c, total_c), ("macro", sel_m, caps_m, total_m)):
                if sel.numel() == 0:
                    continue
                if sel.numel() == B:
                    lg, v, _, ad = self.jagged_heads(obs, sub_caps, sub_total, dedup, which, ew)
                    return (lg, v, ad) if adv else (lg, v)
                sub = {k: x.index_select(0, sel) for k, x in obs.items()}
                lg, v, _, ad = self.jagged_heads(sub, sub_caps, sub_total, dedup, which, ew)
                if logits is None:
                    logits, value = lg.new_zeros(B, ACTIONS), v.new_zeros(B, *v.shape[1:])
                    advs = lg.new_zeros(B, ACTIONS) if adv else None
                logits = logits.index_copy(0, sel, lg)
                value = value.index_copy(0, sel, v)
                if adv:
                    advs = advs.index_copy(0, sel, ad)
                lengths = lengths.index_copy(0, sel, self.last_lengths)
                for name, c in self.last_counts.items():
                    counts[name] = counts.get(name, lengths.new_zeros(B)).index_copy(0, sel, c)
            self.last_lengths, self.last_counts = lengths, counts
            if logits is None:  # an empty batch: no pass; the model's dtype
                empty = (ew.new_zeros(0, ACTIONS), self._value_zeros(ew, 0))
                return (*empty, ew.new_zeros(0, ACTIONS)) if adv else empty
            return (logits, value, advs) if adv else (logits, value)
        logits, v, w, ad = self.jagged_heads(obs, caps, total, dedup, stack if self.split_routing else None, ew, max_docs)
        value = self.route(v, w, self.turns(obs) if w is not None else None, stack)
        return (logits, value, ad) if adv else (logits, value)

    def split_jagged(self, obs: dict[str, torch.Tensor]) -> tuple:
        """`forward_jagged`'s ``split`` of ``obs`` under ``stacks="two"``, with two host syncs: the
        combat and macro rows (`split_rows`: the count) and both sub-batches' per-type caps and
        sequence totals (their token counts in one read, rounded as the exact pass rounds them)."""
        sel_c, sel_m = self.split_rows(self.turns(obs))
        fixed = len(self.featurizer.fixed_types)
        counts = [self.featurizer.counts({k: x.index_select(0, sel) for k, x in obs.items()}) for sel in (sel_c, sel_m)]
        sums = torch.stack([XA.reduce(n, c) for cs in counts for n, c in cs.items()]).tolist()
        out = [sel_c, sel_m]
        for sel, cs in zip((sel_c, sel_m), counts):
            tot, sums = sums[: len(cs)], sums[len(cs):]
            tokens = sum(int(x) for name, x in zip(cs, tot) if name not in G.AUX and name not in XA.NAMES)  # units are no tokens
            out += [dict(zip(cs, (int(x) for x in tot))), jagged.round_total(tokens + sel.numel() * fixed)]
        return tuple(out)

    def jagged_heads(
        self, obs: dict[str, torch.Tensor], caps: dict[str, int], total: int, dedup: bool = False, which: str | None = None,
        ew: torch.Tensor | None = None, max_docs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """`forward_jagged` up to the critics: ``(logits, V, W, A)``, ``W`` None under
        ``stacks="one"`` (`values`), ``A`` the advantage head's output (None without it, and under ``a_arch="option"``,
        whose head runs in the padded pass alone: module docs "The advantage head"). What `graphs.StaticRunner` captures: a graph holds both
        critics' outputs (and A) and the runner routes after the replay, so one graph per shape serves
        every ``stack``. Under ``stacks="two"`` and with the W tower (`split_routing`) ``which`` names the stack every
        sample runs through (`stack_of`) and the pass returns ``(its logits, its value, None, its A)``: a graph per shape
        and stack. ``ew``: the embedding weight, else `TokenEncoder.weight` (cached without gradients). ``max_docs``: the batch's
        documents for the fused attention's tiles (`forward_jagged`; None: the block ranges' walk); an int the compiled pass takes
        as a symbolic size, so the exact passes with it and the graphed passes without are two compiled variants."""
        if ew is None:
            ew = self.encoder.weight()
        # The fused blocks' weights (`use_kernels`' block="fused"), outside the compiled pass and the graphs; reallocated (another
        # device or inference-mode state): the graphs read the old tensors, so they go.
        if self._fused_refresh() and self.static is not None:
            self.static.drop_graphs()
        aux = xaux = None
        if self.gauntlet is not None:  # the evaluator's entries of the caps: the units are built here, not in the pass
            aux = {k: v for k, v in caps.items() if k in G.AUX or k in G.WIDTHS}
            caps = G.without_aux(caps)
        if self.xattn is not None:  # the cross-attention's: its groups are built here (`_xattn_pass`), not in the pass
            xaux = {k: v for k, v in caps.items() if k in XA.NAMES}
            caps = XA.without(caps)
        if self.compiled and not dedup:
            # Slot counts of at least 2: Dynamo specialises the ints 0 and 1 (a recompile per
            # pattern of empty token types; past its recompile limit the pass runs eagerly).
            caps = {k: max(int(v), 2) for k, v in caps.items()}
        gunits = gfeat = xin = None
        if aux is not None:
            gunits, gfeat = self._gauntlet_pass(obs, aux, caps["ACTION"])
        if xaux is not None:
            xin = self._xattn_pass(obs, xaux)
        if self.compiled and not dedup:
            # `use_kernels`' combo_kernels: the passes without gradients alone (a pass with gradients keeps the plain compile).
            fn = self._combo_pass() if self.combo_kernels and not torch.is_grad_enabled() else self._jagged_compiled
            out = fn(obs, ew, caps, total, False, None, which, None, gunits, gfeat, xin, None, max_docs)
        elif self._featurize_compiled is not None:  # `compile_featurizer`: the eager pass's featurizer compiled
            out = self._jagged(obs, ew, caps, total, dedup, self._trunks(which)[1], which, self.featurize, gunits, gfeat, xin, self._xattn_fn,
                               max_docs)
        else:
            out = self._jagged(obs, ew, caps, total, dedup, self._trunks(which)[1], which, None, gunits, gfeat, xin, self._xattn_fn, max_docs)
        logits, v, w, adv, self.last_lengths, self.last_counts = out
        return logits, v, w, adv

    def _gauntlet_pass(self, obs: dict[str, torch.Tensor], aux: dict[str, int], action_cap: int) -> tuple[dict, dict]:
        """A static pass's deck evaluator units and their features (`gauntlet` module docs "How it rides the passes"),
        eagerly, before the pass: every `gauntlet.AUX` type with at least 2 slots (invalid ones past the units: the
        pass's inputs keep one structure and no size 0 or 1, so the compiled function compiles as often as without
        the flag), the widths as the caps give them. Caps without the units' counts (a caller's own) are counted here,
        with a host sync."""
        if G.AUX[0] not in aux:
            n = self.featurizer.counts(obs)
            aux = {**{k: int(n[k].sum()) for k in G.AUX}, **aux}
        caps = {k: max(int(aux[k]), 2) for k in G.AUX}
        caps.update({k: int(aux[k]) for k in G.WIDTHS if k in aux})
        g = self.featurizer.gauntlet_units(obs, caps, action_cap)
        return {k: g[k] for k in G.INDEX_KEYS if k in g}, G.evaluate(self, g)

    def _xattn_pass(self, obs: dict[str, torch.Tensor], aux: dict[str, int]) -> dict | None:
        """A static pass's cross-attention groups (`xattn.prepare`; `xattn` module docs "How it rides the passes"),
        eagerly, before the pass; None when it has none (the pass then runs no block). Its caps rounded onto a bounded
        set (`xattn.round_caps`: an exact pass's as a graphed one's), so the compiled pre-pass and evaluator chunk see a
        handful of shapes. Caps without the counts (a caller's own) are counted here, with a host sync."""
        if XA.AUX[0] not in aux:
            n = self.featurizer.counts(obs)
            aux = dict(zip(XA.NAMES, (int(v) for v in torch.stack([XA.reduce(k, n[k]) for k in XA.NAMES]).tolist())))  # one sync
        if int(aux["XOPT"]) + int(aux["XBASE"]) == 0:
            return None
        caps = XA.round_caps(aux, obs["relics"].shape[1])
        return XA.prepare(self.featurizer, self.xattn_net, obs, self.xattn.cfg, caps, self._xattn_prep)

    def _xattn_jagged(self, out: torch.Tensor, tok: torch.Tensor, bags: Bags, r: torch.Tensor, xin: dict, w: torch.Tensor,
                      fn=None) -> torch.Tensor:
        """The groups' logit terms ``[G]`` of a jagged pass (`xattn.OptionXAttn.packed`): ``R'`` the GLOBAL outputs
        ``r``, ``A'`` each group's ACTION token's, ``X'`` the eligible rows' outputs packed by row (detached;
        `xattn.x_layout`'s ``x_seq``). ``fn``: the block's pass (a compiled twin in the eager passes; the module's,
        inlined, in the compiled one)."""
        R_g = r.index_select(0, xin["g_b"])
        A_g = out.index_select(0, tok[bags.slices["ACTION"]].index_select(0, xin["g_act"]))
        seq = xin["x_seq"]
        X_ = torch.cat([out.detach(), out.new_zeros(1, out.shape[1])]).index_select(0, torch.where(seq >= 0, seq, out.shape[0]))
        return (fn or self.xattn.packed)(R_g, A_g, X_, xin, w, self.encoder.tables.code["Q"], self.featurizer._encounters(), self.amp)

    def _jagged(self, obs, w, caps, total: int, dedup: bool = False, trunk=None, which: str | None = None, featurize=None,
                gunits=None, gfeat=None, xin=None, xfn=None, max_docs: int | None = None):
        """``(logits, V, W or None, A or None, lengths, counts)``: the jagged pass, compiled whole by
        `compile_trunk` (``which``, the stack under ``stacks="two"``, is a constant it specialises
        on: one compiled variant per stack); ``A`` the advantage head's output (`_advantages`, None without the head).
        ``featurize``: the featurizer's call (`featurize`,
        `compile_featurizer`'s) in an eager pass; None, the module's (the compiled pass inlines it).
        ``gunits``, ``gfeat``: the deck evaluator's units of the pass and their features (`_gauntlet_pass`), built by
        `jagged_heads` before it; None without the flag. ``xin``: the cross-attention's groups (`_xattn_pass`), None
        without the flag or a group; ``xfn`` the block's pass (`_xattn_jagged`). ``max_docs``: the batch's documents for the fused
        attention's tiles (`jagged_heads`), built once here with the attention kernel's other inputs for the trunk and the tower
        (`attn_inputs`)."""
        module, w_pi, critic = self.stack_of(which)
        bags = self.featurizer(obs, caps=caps) if featurize is None else featurize(obs, caps)
        if dedup:
            bags.valid = None  # every slot is a token: the packed bags, so `embed` may share them
        # The encoder in bfloat16 (`use_kernels`' amp_encoder: 1 the mixers' GEMMs, 2 the residual stream too): the leaf
        # passes' amp alone, never a pass with gradients.
        enc = self.amp_encoder if self.amp and not torch.is_grad_enabled() else 0
        flat = self.encoder.embed(bags, w, amp=enc >= 1)
        if gunits is not None:  # ``--gauntlet``: the evaluator's projected features (`gauntlet.inject`)
            flat = G.inject(self, flat, bags, gfeat, gunits)
        # The block mask at the block of the attention kernel this pass runs (`use_kernels`; `kernels_in_use` with the pass's amp,
        # as the trunk resolves it inside its autocast below; the trunk's and the tower's kernels are one), and what that kernel
        # reads beside the batch, made once for both (`attn_inputs`: the packed attributes, the fused attention's key ranges and
        # the documents' tiles of ``max_docs``).
        kernel = kernels_in_use(module, flat, self.amp)[1]
        j = jagged.pack(flat, bags.b, bags.pos, bags.creature, bags.src, bags.action, bags.lengths, total, mask_block(kernel))
        attn_in = attn_inputs(j, kernel, max_docs)  # (not ``ins``: the W tower's own inputs module below)
        tw = None
        w_add = None  # the W tower's own inputs at the packed positions (module docs "The W tower's own inputs"); float32, outside the amp
        if which == "macro" and self.w_tower is not None and self.w_tower.inputs is not None:
            ins = self.w_tower.inputs
            w_add = ins.add_jagged(ins.rows(self.featurizer, obs), bags.b, bags.kind, bags.src, bags.action, j.tok, j.doc, total)
        # amp_encoder 2: the tokens enter the trunk in bfloat16, so its residual stream and its LayerNorms' reads are bfloat16
        # (the statistics float32, as autocast has it); the final LayerNorm still writes float32.
        x_in = j.x.to(torch.bfloat16) if enc >= 2 else j.x
        with torch.autocast(flat.device.type, dtype=torch.bfloat16, enabled=self.amp):
            out = (trunk or module.forward_jagged)(x_in, j.doc, j.creature, j.src, j.act, j.kv_num, j.kv_idx, attn_in)
            if self._towered(which):  # the stack's tower (module docs "The W tower", "The V tower"): inlined in the compiled pass
                tower = self._tower_jagged(which, trunk is not None)
                x_t = out.detach() if which == "macro" and self.w_tower_detach else out
                if w_add is not None:  # the W tower's own inputs added at their tokens' positions
                    x_t = x_t + w_add.to(x_t.dtype)
                tw = tower(x_t, j.doc, j.creature, j.src, j.act, j.kv_num, j.kv_idx, attn_in)
        if out.dtype in (torch.bfloat16, torch.float16):
            out = out.float()
        tok = j.tok.clamp(max=total - 1)  # a slot of no token reads a real row (its result is dropped)
        r = out.index_select(0, tok[bags.slices["GLOBAL"]])  # one per sample, in sample order
        rv = out.index_select(0, tok[bags.slices["VALUE"]]) if self.cfg.value_token else r
        rv_trunk = rv  # the advantage head's (the trunk's VALUE output, whatever W reads)
        if tw is not None:  # the critic's readout: the tower's output at the VALUE token (float32 out of amp, as the trunk's)
            tw = tw.float() if tw.dtype in (torch.bfloat16, torch.float16) else tw
            rv = tw.index_select(0, tok[bags.slices["VALUE" if self.cfg.value_token else "GLOBAL"]])
        sl = bags.slices["ACTION"]
        b, a = bags.b[sl], bags.action[sl]
        pg = self.groups(obs) if self.policy_heads == "kind3" else None
        acts = out.index_select(0, tok[sl])  # the action tokens' outputs
        lq = (self.policy(acts, b, pg, w_pi) * r.index_select(0, b)).sum(-1) / math.sqrt(self.d)
        col = torch.where(bags.pos[sl] >= 0, a, ACTIONS)  # a slot of no token: a spare column
        logits = out.new_zeros(bags.batch, ACTIONS + 1).index_put((b, col), lq)
        if xin is not None:  # ``--xattn``: each group's second term at its action (a lost group's at the spare column)
            extra = self._xattn_jagged(out, tok, bags, r, xin, w, xfn)
            logits = logits.index_put((xin["g_b"], xin["g_col"]), extra.to(logits.dtype), accumulate=True)
        logits = logits[:, :ACTIONS]
        dk = self.kinds(obs) if self.value_heads == "kind" else None
        adv = None
        if self.a_head is not None and self.a_arch == "mlp":  # (module docs "The advantage head"): at each action index as the
            # logits, the spare column too (the option head never runs here: `check_adv`)
            ah = self._advantages(acts, rv_trunk.index_select(0, b), None if dk is None else dk.index_select(0, b))
            adv = out.new_zeros(bags.batch, ACTIONS + 1).index_put((b, col), ah)[:, :ACTIONS]
        if which is not None:
            return logits, self._critic(critic, rv, dk), None, adv, bags.lengths, bags.counts
        v, wv = self.values(rv, dk)
        return logits, v, wv, adv, bags.lengths, bags.counts

    def forward_with_w(self, obs: dict[str, torch.Tensor], rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(logits [B, 256], value [B], W [R])``: the routed pass (`forward`) and the macro
        critic's value at ``rows [R]`` (long, rows of ``obs``; what ``self(obs[rows],
        stack="macro")[1]`` gives), in one pass where the layout allows (module docs "The learner's
        host gaps"; the trainer's ``--learn-fold-x0``, the ``x0`` rows' W loss): in the jagged
        layout under ``stacks="two"`` the rows run through the macro stack appended to the routed
        pass's macro sub-batch (`graphs.StaticRunner`; exact passes, no graph), under ``"shared"``
        their W is the one pass's ``w``; in the padded layout a second ``stack="macro"`` pass over
        the rows, as before. The rows' W equals the second pass's up to float reassociation (another
        batch composition: other matmul heights, another packed sequence), and so do the routed
        outputs of the macro rows under ``"two"`` (their sub-batch has the rows appended)."""
        if self.stacks == "one":
            raise ValueError("stacks='one' has no macro critic: forward_with_w needs stacks shared or two")
        self.featurizer.check_paths(obs)  # (as `forward`)
        train = "padded" if self.amp else self.train_layout
        if (train if torch.is_grad_enabled() else self.layout) == "jagged":
            self._refuse_wi(obs)
            return self.static(obs, None, w_rows=rows)
        logits, value = self(obs)
        return logits, value, self({k: x.index_select(0, rows) for k, x in obs.items()}, stack="macro")[1]

    def can_policy_only_padded(self) -> bool:
        """Whether `policy_logits_padded` is an exact substitute for `forward(...)[0]` (shared trunk & policy,
        no advantage head, no option cross-attention, no gauntlet, padded layout)."""
        return (self.stacks == "shared" and self.a_head is None and self.xattn is None
                and self.gauntlet is None and self.layout == "padded")

    @torch.no_grad()
    def policy_logits_padded(
        self, obs: dict[str, torch.Tensor], feat: Featurizer | None = None, max_chunk: int = 192
    ) -> torch.Tensor:
        """``[B, 256]`` float32 policy logits ONLY on the padded path (skips unused ``w_tower``, critic heads,
        and combat/macro routed batch splits): exact substitute for `forward(obs)[0]` when leaf values come from
        a separate ``combat_v_net`` / ``macro_w_net``. ``feat`` may live on CPU while the agent runs on CUDA."""
        featurizer = self.featurizer if feat is None else feat
        featurizer.check_paths(obs)
        bags = featurizer(obs)
        flat = self.encoder.embed(bags)
        dev = flat.device
        nb = dev.type == "cuda"
        B = bags.batch
        lengths = bags.lengths.to(dev, non_blocking=nb) if bags.lengths.device != dev else bags.lengths
        self.last_lengths = lengths
        self.last_counts = bags.counts
        b_all = bags.b.to(dev, non_blocking=nb) if bags.b.device != dev else bags.b
        pos_all = bags.pos.to(dev, non_blocking=nb) if bags.pos.device != dev else bags.pos
        kind_all = bags.kind.to(dev, non_blocking=nb) if bags.kind.device != dev else bags.kind
        cre_all = bags.creature.to(dev, non_blocking=nb) if bags.creature.device != dev else bags.creature
        src_all = bags.src.to(dev, non_blocking=nb) if bags.src.device != dev else bags.src
        act_all = bags.action.to(dev, non_blocking=nb) if bags.action.device != dev else bags.action
        pg = None
        if self.policy_heads == "kind3":
            scal = obs["scalars"]
            pg = self.groups({"scalars": scal.to(dev, non_blocking=nb) if scal.device != dev else scal})
        trunk = self._trunks("combat")[0]
        _, w_pi, _ = self.stack_of("combat")
        scale = 1.0 / math.sqrt(self.d)

        def run_chunk(toks: Tokens, grp: torch.Tensor | None, act_b: torch.Tensor, act_p: torch.Tensor, act_id: torch.Tensor) -> torch.Tensor:
            rel = relations(toks)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bool(self.amp)):
                out = trunk(toks.x, *rel)
            if out.dtype in (torch.bfloat16, torch.float16):
                out = out.float()
            B_c, L_c, d_c = out.shape
            fl = out.reshape(B_c * L_c, d_c)
            first = torch.arange(B_c, device=dev) * L_c
            r = fl.index_select(0, first + (toks.kind == TYPE["GLOBAL"]).long().argmax(1))
            a = fl.index_select(0, act_b * L_c + act_p)
            lq = (self.policy(a, act_b, grp, w_pi) * r.index_select(0, act_b)).sum(-1) * scale
            lg = out.new_zeros(B_c, ACTIONS)
            lg[act_b, act_id] = lq
            return lg

        # Use length-sorted chunking when B > max_chunk (prevents VRAM spilling on 8GB GPUs & trims padding)
        # or when multiple length buckets save quadratic attention work.
        k_buck = max(1, min(self.buckets, B // self.min_bucket))
        if max_chunk > 0 and B > max_chunk:
            k = max(k_buck, -(-B // max_chunk))
        else:
            k = k_buck
        if k == 1:
            toks = pack(flat, b_all, pos_all, kind_all, cre_all, src_all, act_all, B, _round_up(bags.length, self.pad_multiple))
            sl_a = bags.slices["ACTION"]
            return run_chunk(toks, pg, b_all[sl_a], pos_all[sl_a], act_all[sl_a])
        order = lengths.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(B, device=dev)
        size = -(-B // k)
        part = rank[b_all] // size
        logits = flat.new_zeros(B, ACTIONS, dtype=torch.float32)
        for c in range(k):
            sel = (part == c).nonzero().flatten()
            samples = order[c * size : (c + 1) * size]
            B_c = int(samples.shape[0])
            if B_c == 0:
                continue
            length = _round_up(int(lengths[samples].max()), self.pad_multiple)
            sb = rank[b_all[sel]] - c * size
            sp = pos_all[sel]
            sa = act_all[sel]
            toks = pack(flat.index_select(0, sel), sb, sp, kind_all[sel], cre_all[sel], src_all[sel], sa, B_c, length)
            is_act = sa >= 0
            grp_c = None if pg is None else pg.index_select(0, samples)
            logits[samples] = run_chunk(toks, grp_c, sb[is_act], sp[is_act], sa[is_act])
        return logits

    def forward(self, obs: dict[str, torch.Tensor], stack: str | None = None, adv: bool = False,
                adv_rows: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """``(logits [B, 256], value [B])``; ``stack`` None (the routed pass), "macro" or "combat"
        (module docs; `route`). ``adv``: ``(logits, value, A [B, 256])``, ``A`` the advantage head's output at each legal
        action's index, 0 elsewhere (module docs "The advantage head"; ValueError without the head). ``adv_rows`` (bool
        ``[B]``, with ``adv``): the rows whose A the caller reads; the option head computes A there alone (0 at the other
        rows: the play-time callers score the ``--adv-kinds`` rows alone), the MLP head everywhere as before (it is cheap;
        the jagged layout ignores the mask)."""
        self.check_stack(stack)
        self.check_adv(adv, adv_rows=adv_rows)
        # Draft 15: a `paths` table narrower than the schema's is refused by name here, before any layout (a CUDA graph's
        # replay copies the batch into buffers of the schema's width first: its own size error otherwise).
        self.featurizer.check_paths(obs)
        # With gradients: the training layout, except under amp (FlexAttention's bfloat16 backward
        # with the relation biases finds no kernel in torch 2.13), the padded one; inside `eager_padded` the padded one.
        train = "padded" if self.amp else self.train_layout
        if not self._eager_padded and (train if torch.is_grad_enabled() else self.layout) == "jagged":
            self._refuse_wi(obs)
            return self.static(obs, stack, adv=adv)
        wi = self.wi_tokens(obs)  # the WhatIf slots (module docs "The WhatIf tokens"), the W tower's extra input; None: none
        wx = self.w_inputs_of(obs)  # the W tower's own inputs (module docs "The W tower's own inputs"); None: none
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self._a_only):  # (`a_only`: the tokens without gradients)
            bags = self.featurizer(obs)
            self.last_lengths, self.last_counts = bags.lengths, bags.counts
            xin = sink = ew = None
            if self.xattn is not None:  # ``--xattn``: the groups (exact counts, a sync); the trunk's outputs kept for the block
                xin = XA.prepare(self.featurizer, self.xattn_net, obs, self.xattn.cfg)
                sink = [] if xin is not None else None
                ew = self.encoder.weight()
            flat = self.encoder.embed(bags) if ew is None else self.encoder.embed(bags, ew)
            if self.gauntlet is not None and bags.gauntlet is not None:  # ``--gauntlet``: the evaluator's projected features
                flat = G.inject(self, flat, bags, G.evaluate(self, bags.gauntlet))
        B = bags.batch
        dk = self.kinds(obs) if self.value_heads == "kind" else None
        pg = self.groups(obs) if self.policy_heads == "kind3" else None
        tn = self.turns(obs) if self.w is not None else None
        k = max(1, min(self.buckets, B // self.min_bucket))
        meta = (bags.kind, bags.creature, bags.src, bags.action)
        if k == 1:
            logits, value, ad = self._heads(pack(flat, bags.b, bags.pos, *meta, B, _round_up(bags.length, self.pad_multiple)), dk, pg, tn,
                                            stack, sink, None if sink is None else torch.arange(B, device=flat.device), adv, adv_rows, wi,
                                            wx)
            if sink is not None:  # (`a_only`: the cross-attention's terms without gradients too)
                with torch.set_grad_enabled(torch.is_grad_enabled() and not self._a_only):
                    logits = self._xattn_padded(logits, sink, xin, ew)
            return (logits, value, ad) if adv else (logits, value)
        # Samples of similar length together: less padding, and attention costs length squared.
        order = bags.lengths.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(B, device=order.device)
        size = -(-B // k)
        part = rank[bags.b] // size  # each token's part
        logits = flat.new_zeros(B, ACTIONS)
        value = self._value_zeros(flat, B)
        advs = flat.new_zeros(B, ACTIONS) if adv else None
        for c in range(k):
            sel = (part == c).nonzero().flatten()
            samples = order[c * size : (c + 1) * size]
            length = _round_up(int(bags.lengths[samples].max()), self.pad_multiple)
            toks = pack(flat.index_select(0, sel), rank[bags.b[sel]] - c * size, bags.pos[sel], *(m[sel] for m in meta), samples.shape[0], length)
            lg, v, ad = self._heads(toks, None if dk is None else dk[samples], None if pg is None else pg[samples],
                                    None if tn is None else tn[samples], stack, sink, samples, adv,
                                    None if adv_rows is None else adv_rows[samples],
                                    None if wi is None else {kk: x.index_select(0, samples) for kk, x in wi.items()},
                                    None if wx is None else {kk: x.index_select(0, samples) for kk, x in wx.items()})
            logits[samples] = lg
            value[samples] = v
            if adv:
                advs[samples] = ad
        if sink is not None:  # (`a_only`: the cross-attention's terms without gradients too)
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self._a_only):
                logits = self._xattn_padded(logits, sink, xin, ew)
        return (logits, value, advs) if adv else (logits, value)

    def _xattn_padded(self, logits: torch.Tensor, sink: list, xin: dict, ew: torch.Tensor) -> torch.Tensor:
        """``logits`` plus the groups' terms (`xattn.OptionXAttn.dense`, the reference kernel) from the padded passes'
        trunk outputs (``sink``: each pass's ``(rows, outputs [n, L, d], tokens)``): ``R'`` each row's GLOBAL output,
        ``A'`` each group's ACTION token's, ``X'`` each eligible row's outputs padded (detached). Eager, with syncs."""
        B = logits.shape[0]
        dev = logits.device
        d = self.d
        g_b, g_slot, g_valid = xin["g_b"], xin["g_slot"], xin["g_valid"]
        G = g_b.shape[0]
        row_on = xin["row_on"]
        rank = row_on.long().cumsum(0) - 1
        n_rows = int(row_on.sum())
        Lx = max(int(o.shape[1]) for _, o, _ in sink)
        R = logits.new_zeros(B, d)
        A_g = logits.new_zeros(G, d)
        Xd = logits.new_zeros(n_rows, Lx, d)
        xv = torch.zeros(n_rows, Lx, dtype=torch.bool, device=dev)
        for rows, out, t in sink:
            n, L = out.shape[0], out.shape[1]
            ar = torch.arange(n, device=dev)
            R = R.index_copy(0, rows, out[ar, (t.kind == TYPE["GLOBAL"]).long().argmax(1)])
            loc = torch.full((B,), -1, dtype=torch.long, device=dev).index_copy(0, rows, ar)
            lb = loc.index_select(0, g_b)
            sel = (g_valid & (lb >= 0)).nonzero().flatten()
            if sel.numel():
                lbs = lb.index_select(0, sel)
                pos = (t.action.index_select(0, lbs) == g_slot.index_select(0, sel)[:, None]).long().argmax(1)
                A_g = A_g.index_copy(0, sel, out[lbs, pos])
            el = row_on.index_select(0, rows).nonzero().flatten()
            if el.numel():
                at = rank.index_select(0, rows.index_select(0, el))
                Xd = Xd.index_copy(0, at, F.pad(out.detach().index_select(0, el), (0, 0, 0, Lx - L)))
                xv = xv.index_copy(0, at, F.pad(t.kind.index_select(0, el), (0, Lx - L), value=-1) >= 0)
        g_row = torch.where(g_valid, rank.index_select(0, g_b), 0).clamp(min=0)
        extra = self.xattn.dense(R.index_select(0, g_b), A_g, Xd, xv, g_row, xin, ew, self.encoder.tables.code["Q"], self.featurizer._encounters(),
                                 self.amp)
        full = torch.cat([logits, logits.new_zeros(B, 1)], 1)
        return full.index_put((g_b, xin["g_col"]), extra.to(full.dtype), accumulate=True)[:, :ACTIONS]
