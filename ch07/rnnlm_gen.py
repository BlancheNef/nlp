import argparse

import numpy as np
from common.funtions import softmax
from ch06.better_rnnlm import BetterRnnlm
from dataset import ptb

class RnnlmGen(BetterRnnlm):
    def generate(self, start_id, skip_ids=None, sample_size=100):
        """从一个词 ID 或一串词 ID 续写，sample_size 包含前导词。"""
        if isinstance(start_id, (int, np.integer)):
            word_ids = [int(start_id)]
        else:
            word_ids = list(start_id)
        if not word_ids:
            raise ValueError("前导句至少要有一个词")
        self.reset_state()

        # 第一次读入整段前导句，之后每次只读入新生成的一个词。
        x = np.array([word_ids])
        skip_ids = [] if skip_ids is None else list(skip_ids)

        while len(word_ids) < sample_size:
            scores = self.predict(x)[0, -1].copy()

            if skip_ids:
                scores[skip_ids] = -np.inf
                if np.isneginf(scores).all():
                    raise ValueError("没有可抽样的词，请检查 skip_ids")

            p = softmax(scores)
            word_id = int(np.random.choice(len(p), p=p))
            word_ids.append(word_id)
            x = np.array([[word_id]])

        return word_ids


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="用 BetterRnnlm 续写英文")
    parser.add_argument('prompt', nargs='?', help='用引号括起来的英文前导句')
    args = parser.parse_args()
    prompt = args.prompt if args.prompt is not None else input('请输入英文前导句：')
    prompt = prompt.strip()
    if not prompt:
        parser.error('前导句至少要有一个词')

    word_to_id, id_to_word = ptb.load_vocab()
    unk_id = word_to_id['<unk>']
    start_ids = [word_to_id.get(word, word_to_id.get(word.lower(), unk_id))
                 for word in prompt.split()]
    skip_ids = [word_to_id[word] for word in ('N', '<unk>', '$')]

    model = RnnlmGen(vocab_size=len(word_to_id))
    model.load_params('./BetterRnnlm.pkl')
    word_ids = model.generate(start_ids, skip_ids, sample_size=len(start_ids) + 99)
    continuation = ' '.join(id_to_word[i] for i in word_ids[len(start_ids):])
    print(f'{prompt} {continuation}'.replace(' <eos>', '.\n'))

