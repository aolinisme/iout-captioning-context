from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def _as_coco_dict(items):
    return {
        i: [{"caption": caption} for caption in captions]
        for i, captions in enumerate(items)
    }


def _as_plain_dict(coco_dict):
    plain = {}
    for key, captions in coco_dict.items():
        plain[key] = [
            item["caption"] if isinstance(item, dict) else item
            for item in captions
        ]
    return plain


def compute_scores(gts, gen):
    if not isinstance(gts, dict):
        gts = _as_coco_dict(gts)
    if not isinstance(gen, dict):
        gen = _as_coco_dict([[caption] for caption in gen])

    tokenizer_error = None
    try:
        tokenizer = PTBTokenizer()
        gts = tokenizer.tokenize(gts)
        gen = tokenizer.tokenize(gen)
    except Exception as exc:
        tokenizer_error = {
            "error": type(exc).__name__,
            "message": str(exc),
        }
        gts = _as_plain_dict(gts)
        gen = _as_plain_dict(gen)

    scorer_specs = [
        (lambda: Bleu(4), "BLEU"),
        (Meteor, "METEOR"),
        (Rouge, "ROUGE"),
        (Cider, "CIDEr"),
    ]
    scores = {}
    if tokenizer_error is not None:
        scores["PTBTokenizer"] = tokenizer_error
    for scorer_factory, method in scorer_specs:
        try:
            scorer = scorer_factory()
            score, _ = scorer.compute_score(gts, gen)
            scores[method] = score
        except Exception as exc:
            scores[method] = {
                "error": type(exc).__name__,
                "message": str(exc),
            }
    return scores
