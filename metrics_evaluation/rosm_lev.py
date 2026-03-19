import numpy as np


class LevenshteinDistance:
    '''
    Enhanced Levenshtein distance (from Hier).
    Permutations can have lower cost via addPermutation (currently unused).
    '''

    def __init__(self):
        self.reduceCost = set()

    def addPermutation(self, c1, c2):
        pass

    def compute(self, text1, text2, remove_spaces=True):
        if remove_spaces:
            text1 = text1.replace(" ", "")
            text2 = text2.replace(" ", "")
        long1 = len(text1)
        long2 = len(text2)
        tab = np.zeros((long1 + 1, long2 + 1))
        tab[0] = [v for v in range(0, long2 + 1)]
        for i in range(1, long1 + 1):
            tab[i][0] = i
            for j in range(1, long2 + 1):
                addDist = tab[i][j - 1] + 1
                removeDist = tab[i - 1][j] + 1
                valDiag = tab[i - 1][j - 1]
                if text1[i - 1] == text2[j - 1]:
                    substDist = valDiag
                else:
                    substDist = valDiag + 1
                tab[i][j] = min((addDist, removeDist, substDist))
        return tab[long1][long2]
