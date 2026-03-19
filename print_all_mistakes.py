import os
import pickle

import numpy as np

from config_loader import model_file_name, class_data
from main import load_model_mine, Data

target_sep_file = "data/src-sep-test.txt"
outputs_dir = "outputs"
all_mistakes_path = os.path.join(outputs_dir, "all_mistakes.txt")
endline = "\n"
sep = " "
space = "_"


def line_to_string(line_tokens, bins, mistake_idx=None):
    out = []
    for x, item in enumerate(line_tokens):
        if item == "<pad>":
            break
        out.append(item)
        if mistake_idx is not None and x == mistake_idx:
            out.append("!<<<")
        if x < len(bins):
            b = bins[x]
            if hasattr(b, "__len__") and len(b) > 0:
                b = b[0]
            out.append(space + " " if float(b) > 0.5 else " ")
    return "".join(out).rstrip()


with open(class_data, "rb") as inp:
    d = pickle.load(inp)

with open(target_sep_file, "r", encoding="utf-8") as f:
    target_content = f.read()

x_test, y_test = d.non_slidng_data(target_content, False)
x_tokenized = d.tokenize(x_test)
model = load_model_mine(model_file_name)
prediction = model.predict(x_tokenized)

pred_binary = np.zeros_like(prediction)
for i in range(prediction.shape[0]):
    for j in range(prediction.shape[1]):
        p = prediction[i][j][0] if prediction.ndim > 2 else prediction[i][j]
        pred_binary[i][j] = 1 if float(p) > 0.5 else 0


def at(arr, i, j):
    v = arr[i][j]
    return int(v[0]) if hasattr(v, "__len__") and len(v) > 0 else int(v)


mistake_count = 0
lines_out = []
for i in range(len(x_test)):
    for j in range(len(x_test[i])):
        if x_test[i][j] == "<pad>":
            break
        gold = at(y_test, i, j)
        pred_val = at(pred_binary, i, j)
        if gold != pred_val:
            mistake_count += 1
            gold_label = "EOW" if gold == 1 else "not EOW"
            pred_label = "EOW" if pred_val == 1 else "not EOW"
            block = [
                "--- Mistake #{} (sentence {}, token index {}) ---".format(mistake_count, i + 1, j),
                "  Gold: {}  |  Predicted: {}".format(gold_label, pred_label),
                "  Line (gold):   {}".format(line_to_string(x_test[i], y_test[i])),
                "  Line (pred):   {}".format(line_to_string(x_test[i], pred_binary[i])),
                "  Line (mark):   {}".format(line_to_string(x_test[i], y_test[i], mistake_idx=j)),
                "",
            ]
            for line in block:
                print(line)
                lines_out.append(line)

total_line = "Total mistakes: {}".format(mistake_count)
print(total_line)
lines_out.append(total_line)

os.makedirs(outputs_dir, exist_ok=True)
with open(all_mistakes_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines_out))
print("Saved to: {}".format(all_mistakes_path))
