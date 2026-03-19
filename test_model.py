import os
import pickle
import random

import numpy as np
import keras
from keras import backend as K
from keras.utils import set_random_seed
from sklearn.metrics import confusion_matrix

from metrics_evaluation.rosm_lev import LevenshteinDistance
from config_loader import (
    model_file_name,
    folder_path,
    class_data,
    embed_dim,
    num_heads,
    ff_dim,
    maxlen,
    step,
    optimizer,
    loss_function,
)

print("starting TESTING transform2bin")

a = random.randrange(0, 2**32 - 1)
a = 1261263827
set_random_seed(a)

test_file_name = "data/src-test.txt"
target_sep_file = "data/src-sep-test.txt"
pred_sep_file = os.path.join("outputs", "pred-sep-test.txt")

sep = ' '
mezera = '_'
endline = "\n"


def F1_score(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())
    return 2 * (precision * recall) / (precision + recall + K.epsilon())


def load_model(model_name):
    return keras.models.load_model(model_name, custom_objects={"F1_score": F1_score})


class Data:
    vocab_size = 0
    embed_dim = embed_dim
    num_heads = num_heads
    ff_dim = ff_dim
    maxlen = maxlen
    step = step
    dict_chars = {}

    def __init__(self, sep, mezera, endline):
        self.sep = sep
        self.space = mezera
        self.endline = endline

    def tokenize(self, input_list):
        num_lines = len(input_list)
        out = np.zeros((num_lines, self.maxlen))
        unk_counter = 0
        for i, line in enumerate(input_list):
            row = np.zeros(self.maxlen)
            for j, c in enumerate(line):
                try:
                    row[j] = self.dict_chars[c]
                except KeyError:
                    row[j] = self.dict_chars["OOV"]
                    unk_counter += 1
            out[i] = row
        print("unknown chars in text:", unk_counter)
        return out

    def _line_to_lev_string(self, char_list, eow_arr):
        s = ''
        for j, c in enumerate(char_list):
            if c == '<pad>':
                break
            if j < len(eow_arr):
                s += c
                if eow_arr[j] == 1:
                    s += self.space
        return s

    def model_test(self, sample_v, valid, model_name, token_counts=None, source_lines=None):
        model = load_model(model_name)
        prediction = model.predict(sample_v)

        assert len(valid) == len(prediction)
        for i in range(len(valid)):
            assert len(valid[i]) == len(prediction[i])

        valid.resize(prediction.shape)

        accuracy_metric = keras.metrics.BinaryAccuracy()
        accuracy_metric.update_state(valid, prediction)
        acc = accuracy_metric.result().numpy()

        precision_metric = keras.metrics.Precision(thresholds=0.5)
        precision_metric.update_state(valid, prediction)
        prec = precision_metric.result().numpy()

        recall_metric = keras.metrics.Recall(thresholds=0.5)
        recall_metric.update_state(valid, prediction)
        rec = recall_metric.result().numpy()

        f1 = F1_score(valid.astype('float32'), prediction).numpy()

        pred2 = np.zeros_like(prediction)
        for i, line in enumerate(valid):
            for j in range(len(line)):
                if prediction[i][j] > 0.5:
                    pred2[i][j] = 1

        ros_distance = LevenshteinDistance()
        n_lines = len(valid)

        if source_lines is not None:
            all_ros_levenstein = 0
            all_valid_chars = 0
            all_pred_chars = 0
            for i in range(n_lines):
                gold_str = self._line_to_lev_string(source_lines[i], valid[i])
                pred_str = self._line_to_lev_string(source_lines[i], pred2[i])
                all_ros_levenstein += ros_distance.compute(pred_str, gold_str, remove_spaces=True)
                all_valid_chars += len(gold_str)
                all_pred_chars += len(pred_str)
            round_place = 4
            avg_RLEV_per_line = round(all_ros_levenstein / n_lines, round_place)
            avg_RLEV_per_valid_char = round(all_ros_levenstein / all_valid_chars, round_place) if all_valid_chars else 0.0
            avg_RLEV_per_pred_char = round(all_ros_levenstein / all_pred_chars, round_place) if all_pred_chars else 0.0
        else:
            total_errors = 0
            for i in range(len(valid)):
                for j in range(len(valid[i])):
                    if valid[i][j] != pred2[i][j]:
                        total_errors += 1
            total_tokens = sum(token_counts) if token_counts is not None else valid.size
            avg_RLEV_per_line = total_errors / n_lines
            avg_RLEV_per_valid_char = total_errors / total_tokens if total_tokens else 0.0
            avg_RLEV_per_pred_char = avg_RLEV_per_valid_char
            all_ros_levenstein = total_errors

        total_tokens = sum(token_counts) if token_counts is not None else valid.size
        y_pred_classes = (prediction > 0.5).astype(int)
        valid_int = valid.astype(int)
        conf_matrix = confusion_matrix(valid_int.flatten(), y_pred_classes.flatten())

        tn, fp, fn, tp = conf_matrix.ravel()
        print("\n" + "=" * 50)
        print("  TEST METRICS")
        print("=" * 50)
        print(f"  Accuracy:       {acc:.4f}")
        print(f"  Precision:      {prec:.4f}")
        print(f"  Recall:         {rec:.4f}")
        print(f"  F1 score:       {f1:.4f}")
        print(f"  RLEV (Levenshtein) total: {int(all_ros_levenstein)}")
        print(f"  Avg RLEV/line:   {avg_RLEV_per_line:.4f}")
        print(f"  Avg RLEV/valid char: {avg_RLEV_per_valid_char:.4f}")
        print(f"  Avg RLEV/pred char:  {avg_RLEV_per_pred_char:.4f}")
        print("-" * 50)
        print("  Confusion matrix (gold \\ pred  0    1)")
        print(f"    True 0 (not EOW):  {tn:>8}  {fp:>8}")
        print(f"    True 1 (EOW):      {fn:>8}  {tp:>8}")
        print("=" * 50 + "\n")

        return prediction, [acc, prec, rec, f1, avg_RLEV_per_line, avg_RLEV_per_valid_char]

    def _line_to_prediction_string(self, text_line, pred_line):
        out = ''
        for i, char in enumerate(text_line):
            if char != "<pad>":
                out += char + self.sep
            if i < len(pred_line):
                p = pred_line[i][0] if pred_line.ndim > 1 else pred_line[i]
                if p > 0.5:
                    out += self.space + self.sep
        return out.rstrip()

    def print_separation(self, text, prediction):
        output = ''
        for j in range(len(text)):
            for i, char in enumerate(text[j]):
                if char != "<pad>":
                    output += char + self.sep
                if prediction[j][i][0] > 0.5:
                    output += self.space + self.sep
            output += self.endline
        return output

    def print_source_and_target_per_line(self, text, target_lines, prediction, max_lines=None):
        for j in range(len(text)):
            if max_lines is not None and j >= max_lines:
                break
            source_tokens = [c for c in text[j] if c != "<pad>"]
            source_str = self.sep.join(source_tokens) if self.sep else ''.join(source_tokens)
            target_str = target_lines[j].rstrip() if j < len(target_lines) else ""
            pred_str = self._line_to_prediction_string(text[j], prediction[j])
            print(f"  Line {j + 1}")
            print(f"    Source:     {source_str}")
            print(f"    Target:     {target_str}")
            print(f"    Prediction: {pred_str}")
            print()

    def non_slidng_data(self, output_file: str, create_dict: bool):
        output_file_pad = []
        list_chars = ['<pad>', 'OOV']

        if self.endline != '':
            output_file = output_file.split(self.endline)
        num_lines = len(output_file)

        binar = np.zeros((num_lines, self.maxlen))

        for i, line in enumerate(output_file):
            if self.sep != '':
                splitted = line.split(self.sep)
            else:
                splitted = list(line)
            num_mezer = 0
            for j, element in enumerate(splitted):
                if element not in list_chars:
                    list_chars.append(element)
                if element == self.space:
                    assert j > 0
                    if j - 1 - num_mezer < self.maxlen:
                        binar[i][j - 1 - num_mezer] = 1
                    num_mezer += 1

            assert num_mezer == len([x for x in splitted if x == self.space])

            new_splitted = [x for x in splitted if x != self.space]
            if len(new_splitted) > self.maxlen:
                new_splitted = new_splitted[:self.maxlen]
            else:
                while len(new_splitted) < self.maxlen:
                    new_splitted.append('<pad>')

            output_file_pad.append(new_splitted)

        del output_file
        line_len = len(output_file_pad[0])
        for line in output_file_pad:
            assert len(line) == line_len

        if create_dict:
            dict_chars = {j: i for i, j in enumerate(list_chars)}
            self.dict_chars = dict_chars
            self.vocab_size = len(dict_chars)
            print(self.vocab_size)

        return output_file_pad, binar


def model_run():
    if not os.path.exists(folder_path):
        raise FileNotFoundError

    print("loading class data")
    with open(class_data, 'rb') as inp:
        d = pickle.load(inp)

    print("model loading...")
    model = load_model(model_file_name)
    model.compile(
        optimizer=optimizer,
        loss=loss_function,
        metrics=["accuracy", "Precision", "Recall", F1_score]
    )
    model.summary()

    print("Testing...")
    with open(target_sep_file, "r", encoding="utf-8") as f:
        target_file_content = f.read()
    target_lines = target_file_content.split(endline) if endline else [target_file_content]

    x_test, y_test = d.non_slidng_data(target_file_content, False)
    token_counts = [len([c for c in line if c != "<pad>"]) for line in x_test]
    n_sentences = len(x_test)
    print("\n  Number of sentences: {}".format(n_sentences))
    print("  Tokens per sentence (min, max, mean): {}, {}, {:.1f}".format(
        min(token_counts), max(token_counts), sum(token_counts) / n_sentences))
    counts_str = ", ".join(str(c) for c in (token_counts[:30] if n_sentences > 30 else token_counts))
    if n_sentences > 30:
        counts_str += " ... ({} sentences total)".format(n_sentences)
    print("  Token counts per sentence: [{}]".format(counts_str))

    x_valid_tokenized = d.tokenize(x_test)
    prediction, metrics = d.model_test(x_valid_tokenized, y_test, model_file_name, token_counts=token_counts, source_lines=x_test)

    print("Sample: source vs target (gold) vs prediction")
    print("-" * 50)
    d.print_source_and_target_per_line(x_test, target_lines, prediction, max_lines=4)

    output = d.print_separation(x_test, prediction)
    os.makedirs("outputs", exist_ok=True)
    with open(pred_sep_file, 'w', encoding="utf-8") as f:
        f.write(output)
    print(f"Predictions written to: {pred_sep_file}")


if __name__ == "__main__":
    model_run()
