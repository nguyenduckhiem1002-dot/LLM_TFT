"""Shared evaluation of decision schemas, exact actions and unordered item assignments."""
from collections import Counter
import json
import re

from coach.vi_en_map import strip_accents


def valid_shape(got, expected):
    if not isinstance(got, dict) or got.keys() != expected.keys():
        return False
    for key, value in got.items():
        if type(value) is not type(expected[key]):
            return False
        if key == "pick" and value not in (1,2,3):
            return False
        if key == "action" and value not in ("save","roll","level"):
            return False
        if isinstance(value,list) and not all(isinstance(n,str) for n in value):
            return False
        if key == "items" and not all(isinstance(v,list) and all(isinstance(n,str) for n in v)
                                      for v in value.values()):
            return False
    return True


def strict_object(text):
    body = text.strip()
    if body.startswith("<think>"):
        body = body.partition("</think>")[2].strip()

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate key")
        return result

    try:
        value = json.loads(body, object_pairs_hook=unique)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def tokens(value):
    if isinstance(value, dict):
        return Counter((strip_accents(unit), strip_accents(item))
                       for unit, items in value.items() for item in items)
    return Counter(map(strip_accents, value))


def f1(left, right):
    size = sum(left.values()) + sum(right.values())
    return 2 * sum((left & right).values()) / size if size else 1.0


def diagnostics(messages, prediction):
    reference = messages[-1]["content"]
    gold = strict_object(reference)
    if gold is None:
        if "object JSON" in messages[0]["content"] or reference.lstrip().startswith("{"):
            return "excluded", {"invalid_reference": 1}

        def words(text):
            return Counter(re.findall(r"\w+", text.split("</think>")[-1].casefold()))

        return "knowledge", {"word_f1": f1(words(reference), words(prediction))}

    primary = next((key for key in ("action", "pick", "holder") if key in gold), None)
    if not primary or not valid_shape(gold, gold):
        return "excluded", {"invalid_reference": 1}
    task = "plan" if "front" in gold else primary
    got = strict_object(prediction)
    valid = valid_shape(got, gold)
    scores = {"valid_json": int(got is not None), "valid_schema": int(valid)}
    for key, expected in gold.items():
        if isinstance(expected, (dict, list)):
            # Empty reference fields are common. Report activity separately
            # so that predicting nothing cannot inflate the average.
            if valid and (expected or got[key]):
                scores[key + "_f1"] = f1(tokens(expected), tokens(got[key]))
            elif not valid and expected:
                scores[key + "_f1"] = 0.0
        else:
            scores[key + "_match"] = int(valid and expected == got[key])
    scores["primary_match"] = scores[primary + "_match"]
    return task, scores
