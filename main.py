# https://keras.io/examples/nlp/text_classification_with_transformer/
# https://netron.app/

import numpy as np
import random
from model_file import model_func
import keras
from keras.utils import set_random_seed
from keras import backend as K
import pickle
import os

from metrics_evaluation.rosm_lev import LevenshteinDistance

from config_loader import (
    MODEL_NAME as model_name,
    model_file_name,
    folder_path,
    class_data,
    history_dict,
    embed_dim,
    num_heads,
    ff_dim,
    maxlen,
    step,
    batch_size,
    epochs,
    repeat,
    optimizer,
    loss_function,
)

print("starting transform2bin")

a = random.randrange(0, 2**32 - 1)
a = 1261263827
set_random_seed(a)
# print("seed = ", a)

# I use the file with spaces to generate both the string without spaces and an array with 0 and 1

# about 25% of model are spaces
# precision = to minimise false alarms
# precision = true positive/(true positive + false positive)
# recall = to minimise missed spaces
# recall = TP/(TP+FN)

# False Positive = false alarm -> wanted to space it but there shouldnt be a space
# False Negative = missed space -> should be spaced but it didnt

# v datasetu momentale 203 znaku zastoupeno pouze jednou

# model_file_name = "model_to_delete"
# training_file_name = "data/en_train.txt"
# validation_file_name = "data/en_val.txt"
# test_file_name = "data/en_test.txt"
# sep = ' '
# mezera = '_'
# endline = "\n"

training_file_name = "data/src-sep-train.txt"
validation_file_name = "data/src-sep-val.txt"
test_file_name = "data/src-sep-test.txt"
sep = ' '
mezera = '_'
endline = "\n"

new = 0 if os.path.exists(model_file_name) else 1
new_class_d = 1


class Data():
    vocab_size = 0         # gets inicialised to the size of dict - if i want to extend with more data
                           # i need to have initially greater vocab size
    embed_dim = embed_dim  # Embedding size for each token
    num_heads = num_heads  # Number of attention heads
    ff_dim = ff_dim        # Hidden layer size in feed forward network inside transformer

    final_file, valid_file = '', ''

    x_train, y_train = '', ''
    x_train_tok = ''
    x_valid, y_valid = '', ''
    x_valid_tok = ''

    dict_chars = {}

    step = step

    maxlen = maxlen

    def __init__(self, sep, mezera, endline):
        super().__init__()
        self.sep = sep
        self.space = mezera
        self.endline = endline

    def tokenize_window(self, input_list):
        num_lines = len(input_list)
        out = np.zeros((num_lines, self.maxlen))
        unk_counter = 0
        # assert self.dict_chars != None
        for i, line in enumerate(input_list):
            l = np.zeros((self.maxlen))
            for j, c in enumerate(line):
                try:
                    l[j] = self.dict_chars[c]
                except KeyError:
                    l[j] = self.dict_chars["OOV"]
                    unk_counter += 1
            out[i] = l
        print("unknown chars in text: ", unk_counter)
        return(out)
    def tokenize(self, input_list):
        num_lines = len(input_list)
        out = np.zeros((num_lines, self.maxlen))
        unk_counter = 0
        # assert self.dict_chars != None
        for i, line in enumerate(input_list):
            l = np.zeros((self.maxlen))
            for j, c in enumerate(line):
                try:
                    l[j] = self.dict_chars[c]
                except KeyError:
                    l[j] = self.dict_chars["OOV"]
                    unk_counter += 1
            out[i] = l
        print("unknown chars in text: ", unk_counter)
        return(out)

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
        model = load_model_mine(model_name)

        prediction = model.predict(sample_v)

        assert len(valid) == len(prediction)
        for i in range(len(valid)):
            assert len(valid[i]) == len(prediction[i])

        valid.resize(prediction.shape)

        accuracy_metric = keras.metrics.BinaryAccuracy()
        accuracy_metric.update_state(valid, prediction)
        acc = accuracy_metric.result().numpy()

        precision_metrics = keras.metrics.Precision(thresholds=0.5)
        precision_metrics.update_state(valid, prediction)
        prec = precision_metrics.result().numpy()

        recall_metrics = keras.metrics.Recall(thresholds=0.5)
        recall_metrics.update_state(valid, prediction)
        rec = recall_metrics.result().numpy()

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

        from sklearn.metrics import confusion_matrix
        y_pred_classes = (prediction > 0.5).astype(int)
        valid_int = valid.astype(int)
        conf_matrix = confusion_matrix(valid_int.flatten(), y_pred_classes.flatten())

        tn, fp, fn, tp = conf_matrix.ravel()
        print("\n" + "=" * 50)
        print("  TEST METRICS")
        print("=" * 50)
        print("  Accuracy:       {:.4f}".format(acc))
        print("  Precision:      {:.4f}".format(prec))
        print("  Recall:         {:.4f}".format(rec))
        print("  F1 score:       {:.4f}".format(f1))
        print("  RLEV (Levenshtein) total: {}".format(int(all_ros_levenstein)))
        print("  Avg RLEV/line:   {:.4f}".format(avg_RLEV_per_line))
        print("  Avg RLEV/valid char: {:.4f}".format(avg_RLEV_per_valid_char))
        print("  Avg RLEV/pred char:  {:.4f}".format(avg_RLEV_per_pred_char))
        print("-" * 50)
        print("  Confusion matrix (gold \\ pred  0    1)")
        print("    True 0 (not EOW):  {:>8}  {:>8}".format(tn, fp))
        print("    True 1 (EOW):      {:>8}  {:>8}".format(fn, tp))
        print("=" * 50 + "\n")

        return prediction, [acc, prec, rec, f1, avg_RLEV_per_line, avg_RLEV_per_valid_char]
    def model_use(self, sample_v, model_name):
        model = load_model_mine(model_name)
        prediction = model.predict(sample_v)
        return prediction
    def print_separation(self, text, prediction):
        output = ''
        for j in range(len(text)):
            # print(text[j])
            # print(prediction[j])
            for i, char in enumerate(text[j]):
                if char != "<pad>":
                    print(char, end=self.sep)
                    output += char
                    output += self.sep
                if prediction[j][i][0] > 0.5:
                # if prediction[j][i] > 0.5:
                    print(self.space, end=self.sep)
                    output += self.space
                    output += self.sep
                i+=1
            print('')
        return output
    def sliding_window(self, output_file: str):  # chunks the data into chunks
        if self.sep != '':
            output_file = output_file.split(self.sep)
        l = len(output_file)

        re_windowed, re_binar, list_chars = [], [], []
        slide, num_space, num_nonspaces = 0, 0, 0
        list_chars.append('OOV')

        while True:
            pos, skipped = 0, 0
            line, line_n = [], []
            # line.append('<bos>')
            while pos < self.maxlen + skipped:  # slide
                element = output_file[slide * self.step + pos]
                assert element != ''
                if element != self.space:
                    if "\n" in element:
                        element = element.replace("\n", "")
                    if element not in list_chars:
                        list_chars.append(element)
                    line.append(element)
                    re_binar.append(0)
                    num_nonspaces += 1
                else:  # element was a space
                    skipped += 1
                    re_binar.pop()
                    re_binar.append(1)
                    num_space += 1
                pos += 1
            # line.append('<eos>')
            re_windowed.append(line)
            # I take a look at the last like without setting pos to 0 and it is too much so it stops
            slide += 1
            if slide * self.step + pos > l:
                # print ("spaces:", num_space)
                # print ("non spaces :", num_nonspaces)
                break

        dict_chars = {j: i for i, j in enumerate(list_chars)}

        num_line = len(re_windowed)
        re_binar = np.array(re_binar)
        re_binar = np.reshape(re_binar, (num_line, self.maxlen))

        assert len(re_binar) == len(re_windowed)
        assert len(re_binar[0]) == len(re_windowed[0])

        if not bool(self.dict_chars):  # empty dicts evaluate as false
            self.dict_chars = dict_chars
        # print(self.dict_chars)
        return re_windowed, re_binar
    def non_slidng_data(self, output_file: str, create_dict: bool):  # chunks the data into chunks
        output_file_pad = []
        binar, list_chars = [], []

        list_chars.append('<pad>')  # code 0
        list_chars.append('OOV')

        if self.endline != '':
            output_file = output_file.split(self.endline)
        num_lines = len(output_file)

        binar = np.zeros((num_lines, self.maxlen))
        assert binar[0].size == self.maxlen

        output_without_space = np.zeros_like(binar)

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
                    if j-1-num_mezer < self.maxlen:
                        binar[i][j-1-num_mezer] = 1  # o jedno predchozi character je nastaveny jako posledni
                    num_mezer += 1  # num mezer in the whole unpadded unshortened text
                    # others dont get processed in terms of spaces

            # remove mezery
            new_splitted = [i for i in splitted if i != self.space]
            # print(new_splitted)
            # print(self.space)
            # assert 0
            assert num_mezer == len([i for i in splitted if i == self.space])

            # pad sentence
            if len(new_splitted) > self.maxlen:
                new_splitted = new_splitted[:self.maxlen]
            else:
                while len(new_splitted) < self.maxlen:
                    new_splitted.append('<pad>')

            output_file_pad.append(new_splitted)

        del output_file
        l = len(output_file_pad[0])

        for line in output_file_pad:
            assert len(line) == l

        if create_dict:
            dict_chars = {j: i for i, j in enumerate(list_chars)}
            self.dict_chars = dict_chars
            self.vocab_size = len(dict_chars)
            print(self.vocab_size)

        return output_file_pad, binar

def F1_score(y_true, y_pred):  # taken from unsuccessful_attempts keras source code
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    recall = true_positives / (possible_positives + K.epsilon())
    f1_val = 2*(precision*recall)/(precision+recall+K.epsilon())
    # print("precision:", precision.numpy(), "recall:", recall.numpy())
    return f1_val
def load_model_mine(model_name):
    return keras.models.load_model(model_name, custom_objects={"F1_score": F1_score})
def join_dicts(dict1, dict2):
    dict = {}
    if dict1 == {}:
        dict = dict2

    if dict1.keys() == dict2.keys():
        pass
    else:
        print(dict1.keys(), " != ", dict2.keys())

    for i in range(len(dict1.keys())):
        history_list = list(dict1.keys())
        # print(history_list[i])
        ar = []
        for item in dict1[history_list[i]]:
            ar.append(item)
        for item in dict2[history_list[i]]:
            ar.append(item)
        dict[history_list[i]] = ar
    # print(dict)
    return dict
# -------------------------------- DATA ---------------------------------------------------------------------------
def process_data():
    d = Data(sep, mezera, endline)
    with open(training_file_name, "r", encoding="utf-8") as f:  # with spaces
        d.final_file = f.read()
        f.close()
    with open(validation_file_name, "r", encoding="utf-8") as ff:
        d.valid_file = ff.read()
        ff.close()

    # SLIDING WINDOW
    # d.x_train, d.y_train = d.sliding_window(d.final_file)
    # d.x_valid, d.y_valid = d.sliding_window(d.valid_file)
    # d.x_train_tok = d.tokenize_window(d.x_train)
    # d.x_valid_tok = d.tokenize_window(d.x_valid)

    # FOR MASKING LAYER
    d.x_train, d.y_train = d.non_slidng_data(d.final_file, True)
    d.x_valid, d.y_valid = d.non_slidng_data(d.valid_file, False)

    d.x_train_tok = d.tokenize(d.x_train)
    d.x_valid_tok = d.tokenize(d.x_valid)

    assert d.x_train_tok.size == d.y_train.size
    assert d.dict_chars["<pad>"] == 0

    # SAVE PARAMETERS:
    def save_object(obj, filename):
        with open(filename, 'wb') as outp:  # Overwrites any existing file.
            pickle.dump(obj, outp, pickle.HIGHEST_PROTOCOL)

    save_object(d, class_data)

    return d
def model_run():
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    if new_class_d:
        print("data preparation...")
        d = process_data()
    else:
        print("loading class data")
        with open(class_data, 'rb') as inp:
            d = pickle.load(inp)
    # --------------------------------- MODEL ---------------------------------------------------------------------------
    print("model starting...")
    if new:
        model = model_func(d.vocab_size, d.maxlen, d.embed_dim, d.num_heads, d.ff_dim)
    else:
        model = load_model_mine(model_file_name)

    model.compile(optimizer=optimizer,
                  loss=loss_function,
                  metrics=["accuracy", "Precision", "Recall", F1_score])
    model.summary()

    # --------------------------------- TRAINING ------------------------------------------------------------------------
    def get_history_dict(dict_name):
        dict_exist = os.path.isfile(dict_name)
        if dict_exist:
            if new:
                q = input(f"Dict with the name {dict_name} exist but we create a new one, ok?")
                if q == "ok":
                    return {}
                else:
                    raise Exception("Dont do this")
            else:
                with open(dict_name, "rb") as file_pi:
                    old_dict = pickle.load(file_pi)
                    return old_dict
        return {}
    old_dict = get_history_dict(history_dict)

    # FITTING
    for i in range(repeat):
        history = model.fit(
            d.x_train_tok, d.y_train, batch_size=batch_size, epochs=epochs,
            validation_data=(d.x_valid_tok, d.y_valid))
        model.save(model_file_name)
        K.clear_session()

        # save model history
        new_dict = join_dicts(old_dict, history.history)
        old_dict = new_dict
        with open(history_dict, 'wb') as file_pi:
            pickle.dump(new_dict, file_pi)
    # ---------------------------------- TESTING ------------------------------------------------------------------------
    print("Testing...")

    with open(test_file_name, "r", encoding="utf-8") as f:
        test_file = f.read()

    x_test, y_test = d.non_slidng_data(test_file, False)
    token_counts = [len([c for c in line if c != "<pad>"]) for line in x_test]
    n_sentences = len(x_test)
    print("\n  Test set: {} sentences".format(n_sentences))
    print("  Tokens per sentence (min, max, mean): {}, {}, {:.1f}".format(
        min(token_counts), max(token_counts), sum(token_counts) / n_sentences))
    counts_str = ", ".join(str(c) for c in (token_counts[:30] if n_sentences > 30 else token_counts))
    if n_sentences > 30:
        counts_str += " ... ({} sentences total)".format(n_sentences)
    print("  Token counts per sentence: [{}]".format(counts_str))

    x_valid_tokenized = d.tokenize(x_test)
    prediction, metrics = d.model_test(x_valid_tokenized, y_test, model_file_name, token_counts=token_counts, source_lines=x_test)

if __name__ == "__main__":
    model_run()