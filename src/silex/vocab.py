"""The words a Silex model writes and the grammar it writes them in, from how its training
columns are drawn: a port of misc.py's make_vocab and make_forbidden_tokens, checked against the
bundled model's vocabulary (tests)."""

from sigpipe.objects.inversion.silex import END, PAD, START, WATER_TABLE, Generation, Vocabulary


def number_word(value: float) -> str:
    """The word of `value` (a depth, a thickness, a coordination number): 2 decimals."""
    return f"{value:.2f}"


def build_vocabulary(generation: Generation) -> Vocabulary:
    """The vocabulary of a model trained on `generation`'s columns, its words in the order its
    network's embedding is trained on: PAD, START, END and WATER_TABLE; each layer's keywords
    ([SOIL1]..., [THICKNESS1]..., [N1]...); every number a column may hold (its water table's
    depths, its thicknesses and its coordination numbers, sorted); its soils. And its grammar,
    WATER_TABLE <depth> ([SOILi] <soil> [THICKNESSi] <m> [Ni] <N>)* END, a layer at least: the
    words each step may not write."""
    layers = range(1, generation.max_layer_count + 1)
    depth_words = [number_word(depth_m) for depth_m in generation.water_table_depths_m.tolist()]
    thickness_words = [
        number_word(thickness_m) for thickness_m in generation.thicknesses_m.tolist()
    ]
    number_words = [number_word(number) for number in generation.coordination_numbers]
    soils = [soil.value for soil in generation.soils]
    values = sorted(
        {
            *generation.water_table_depths_m.tolist(),
            *generation.coordination_numbers,
            *generation.thicknesses_m.tolist(),
        }
    )
    words = (
        PAD,
        START,
        END,
        WATER_TABLE,
        *(f"[SOIL{layer}]" for layer in layers),
        *(f"[THICKNESS{layer}]" for layer in layers),
        *(f"[N{layer}]" for layer in layers),
        *(number_word(value) for value in values),
        *soils,
    )
    allowed: list[list[str]] = [[WATER_TABLE], depth_words]
    for layer in layers:
        allowed += [
            [f"[SOIL{layer}]"] if layer == 1 else [f"[SOIL{layer}]", END],
            soils,
            [f"[THICKNESS{layer}]"],
            thickness_words,
            [f"[N{layer}]"],
            number_words,
        ]
    allowed.append([END])
    return Vocabulary(
        words=words,
        forbidden_indices=tuple(
            tuple(index for index, word in enumerate(words) if word not in set(step))
            for step in allowed
        ),
    )
