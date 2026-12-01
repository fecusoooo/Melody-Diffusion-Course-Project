"""Shared token format and validation from the group's Monophonic-Music-Sample-Dataset.

Source: tools/build_melody_samples.py at a3708d568b2a2f97b57b41a54a4aefffa84aff6e.
Keep meter ordering stable: it is part of the pretrained transformer's embedding IDs.
"""

from fractions import Fraction

HOLD = 128
REST = 129
PAD = 130
STEPS = 128
STEPS_PER_QUARTER = 4
METERS = {'2/4': 2, '3/4': 3, '4/4': 4, '3/8': Fraction(3, 2)}


def decode_tokens(tokens):
    """Return (start, exclusive end, MIDI pitch) events on the step grid."""
    events = []
    padding = False
    for time, token in enumerate(tokens):
        if token == PAD:
            padding = True
            continue
        if padding:
            raise ValueError('PAD must form a trailing suffix')
        if token == HOLD:
            if not events or events[-1][1] != time:
                raise ValueError('orphan HOLD')
            start, _, pitch = events[-1]
            events[-1] = (start, time + 1, pitch)
        elif 0 <= token < HOLD:
            events.append((time, time + 1, token))
        elif token != REST:
            raise ValueError(f'invalid token: {token}')
    return events


def segment_layout(meter):
    steps_per_bar = int(STEPS_PER_QUARTER * METERS[meter])
    bars = STEPS // steps_per_bar
    return bars, bars * steps_per_bar


def sample_tokens(row):
    meter, tokens = row.get('meter'), row.get('tokens')
    if meter not in METERS or row.get('steps_per_quarter') != STEPS_PER_QUARTER:
        raise ValueError('unsupported meter or time resolution')
    _, expected = segment_layout(meter)
    valid = row.get('valid_steps', expected)
    if not isinstance(tokens, list) or len(tokens) != STEPS or type(valid) is not int:
        raise ValueError('expected 128 integer tokens and integer valid_steps')
    if (valid != expected or any(type(token) is not int for token in tokens)
            or any(not 0 <= token <= REST for token in tokens[:valid])
            or tokens[valid:] != [PAD] * (STEPS - valid)):
        raise ValueError('tokens or padding do not match the meter')
    decode_tokens(tokens)
    return tokens, valid
