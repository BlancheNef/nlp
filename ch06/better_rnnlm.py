import numpy as np
from common.time_layer import *
from common.base_model import BaseModel


class BetterRnnlm(BaseModel):
    def __init__(self, vocab_size=10000, wordvec_size=650, hidden_size=650, dropout_ratio=0.5):
        V, D, H = vocab_size, wordvec_size, hidden_size
        rn = np.random.randn

        # 初始化权重
        embed_W = (rn(V, D) / 100).astype('f')
        lstm_Wx1 = (rn(D, 4 * H)/ np.sqrt(D)).astype('f')
        lstm_Wh1 = (rn(H, 4 * H)/ np.sqrt(H)).astype('f')
        lstm_b1 = np.zeros(4* H).astype('f')
        lstm_Wx2 = (rn(H, 4 * H)/ np.sqrt(H)).astype('f')
        lstm_Wh2 = (rn(H, 4 * H)/ np.sqrt(H)).astype('f')
        lstm_b2 = np.zeros(4* H).astype('f')
        affine_b = np.zeros(V).astype('f')

        self.layers = [
            TimeEmbedding(embed_W),
            TimeDropout(dropout_ratio),
            TimeLSTM(lstm_Wx1, lstm_Wh1, lstm_b1, stateful=True),
            TimeDropout(dropout_ratio),
            TimeLSTM(lstm_Wx2, lstm_Wh2, lstm_b2, stateful=True),
            TimeDropout(dropout_ratio),
            TimeAffine(embed_W.T, affine_b)  # 共享权重
        ]
        self.loss_layer = TimeSoftmaxWithLoss()
        self.lstm_layers = [self.layers[2], self.layers[4]]
        self.drop_layers = [self.layers[1], self.layers[3], self.layers[5]]

        # 将所有权重和梯度整理到列表中
        self.params, self.grads = [], []
        for layer in self.layers:
            self.params += layer.params
            self.grads += layer.grads

    def predict(self, xs, train_flg=False):
        for layer in self.drop_layers:
            layer.train_flg = train_flg
        for layer in self.layers:
            xs = layer.forward(xs)
        return xs

    def forward(self, xs, ts, train_flg=True):
        score = self.predict(xs, train_flg)
        loss = self.loss_layer.forward(score, ts)
        return loss 

    def backward(self, dout=1):
        dout = self.loss_layer.backward(dout)
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout 

    def reset_state(self):
        for layer in self.lstm_layers:
            layer.reset_state()

if __name__ == '__main__':
    ### 学习与评价
    from dataset import ptb
    from common.optimizer import SGD
    from common.trainer import RnnlmTrainer
    from common.utils import eval_perplexity

    # 设定超参数
    batch_size = 20
    wordvec_size = 650
    hidden_size = 650  # RNN的隐藏状态向量的元素个数
    time_size = 35  # RNN的展开大小
    lr = 20.0
    max_epoch = 40
    max_grad = 0.25
    dropout = 0.5

    # 导入训练数据
    corpus, word_to_id, id_to_word = ptb.load_data('train')
    corpus_val, _, _ = ptb.load_data('val')
    corpus_test, _, _ = ptb.load_data('test')
    vocab_size = len(word_to_id)
    xs = corpus[:-1]
    ts = corpus[1:]

    # 生成模型
    model = BetterRnnlm(vocab_size, wordvec_size, hidden_size, dropout)
    optimizer = SGD(lr)
    trainer = RnnlmTrainer(model, optimizer)

    best_ppl = float('inf')
    for epoch in range(max_epoch):
        print('epoch: ', epoch + 1, "/", max_epoch)
        trainer.fit(xs, ts, max_epoch=1, batch_size=batch_size, 
                    time_size=time_size, max_grad=max_grad, eval_interval=20)
        model.reset_state()
        ppl = eval_perplexity(model, corpus_val)
        print('valid perplexity: ', ppl)

        if best_ppl > ppl:
            best_ppl = ppl
            model.save_params()
        else:
            lr /= 4.0  # 学习率衰减
            optimizer.lr = lr 
        model.reset_state()
        print('-' * 50)


    # 加载验证集表现最好的模型
    model.load_params()
    model.reset_state()

    ppl_test = eval_perplexity(model, corpus_test)
    print('test perplexity: ', ppl_test)