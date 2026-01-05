import papermill as pm

LANGUAGES = ["amh", "arb", "ben", "deu", "eng", "fas", "hau", "hin", "ita", "khm", "mya", "nep", "ori", "pan", "pol", "rus", "spa", "swa", "tel", "tur", "urd", "zho"]
# LANGUAGES = [ "khm", "mya", "nep", "ori", "pan", "pol", "rus", "spa", "swa", "tel", "tur", "urd", "zho"]
# LANGUAGES = []

for lang in LANGUAGES:
    pm.execute_notebook(
        input_path = "Subtask2.ipynb",
        output_path = f"runs/train_{lang}.ipynb",
        parameters = {"LANG": lang}
    )