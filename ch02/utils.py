import numpy as np
import matplotlib.pyplot as plt
from common.utils import preprocess, cos_similarity, most_similar


def create_co_matrix(corpus, vocab_size, windows_size=1):
    corpus_size = len(corpus)
    co_matrix = np.zeros((vocab_size, vocab_size), dtype=np.int32)

    for idx, word_id in enumerate(corpus):
        for i in range(1, windows_size + 1):
            left_idx = idx - i 
            right_idx = idx + i 

            if left_idx >= 0:
                left_word_id = corpus[left_idx]
                co_matrix[word_id, left_word_id] += 1

            if right_idx < corpus_size:
                right_word_id = corpus[right_idx]
                co_matrix[word_id, right_word_id] += 1
    
    return co_matrix

def ppmi(C, verbose = False, eps=1e-8):
    M = np.zeros_like(C, dtype=np.float32)
    N = np.sum(C)
    S = np.sum(C, axis=0)
    total = C.shape[0] * C.shape[1]
    cnt = 0

    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            pmi = np.log2(C[i, j] * N / (S[i]*S[j]) + eps)
            M[i, j] = max(0, pmi)

            if verbose:
                cnt += 1
                if cnt % (total//100+1) == 0:
                    print('%.lf%% done' % (100*cnt/total))
    return M

if __name__ == '__main__':
    text = 'You say goodbye and I say hello.'
    corpus, word_to_id, id_to_word = preprocess(text)
    print(corpus)

    C = create_co_matrix(corpus, len(word_to_id), 1)
    print(C)

    c0 = C[word_to_id['you']]
    c1 = C[word_to_id['i']]
    print(cos_similarity(c0, c1))

    most_similar('you', word_to_id, id_to_word,  C, top=5)

    W = ppmi(C)

    np.set_printoptions(precision=3)
    print('-'*50)
    print('PPMI')
    print(W)

    U, S, V = np.linalg.svd(W)

    for word, word_id in word_to_id.items():
        plt.annotate(word, (U[word_id, 0], U[word_id, 1]))

    plt.scatter(U[:,0], U[:,1], alpha=0.5)
    plt.show()


    # use PTB dataset
    import sys
    sys.path.append('..')
    from dataset import ptb

    windows_size = 2
    wordvec_size = 100
    corpus, word_to_id, id_to_word = ptb.load_data('train')
    vocab_size = len(word_to_id)
    print('counting co-occurrence...')
    C = create_co_matrix(corpus, vocab_size, windows_size)
    print('calculating PPMI ...')
    W = ppmi(C, verbose=True)

    print('calculating SVD...')
    U, S, V = np.linalg.svd(W)

    word_vecs = U[:, :wordvec_size]
    querys = ['you', 'year', 'car', 'toyota']
    for query in querys:
        most_similar(query, word_to_id, id_to_word, word_vecs, top=5)