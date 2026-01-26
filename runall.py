import papermill as pm

LANGUAGES = ["amh", "arb", "ben", "deu", "eng", "fas", "hau", "hin", "ita", "khm", "mya", "nep", "ori", "pan", "pol", "rus", "spa", "swa", "tel", "tur", "urd", "zho"]


for lang in LANGUAGES:
    pm.execute_notebook(
        # input_path = "baseline.ipynb",
        # input_path="intermediate.ipynb",
        input_path="final.ipynb",
        output_path = f"runs/train_{lang}.ipynb",
        parameters = {"LANG": lang}
    )