import numpy as np

from common.layer import MatMul, SoftmaxWithLoss
from common.optimizer import Adam
from common.trainer import Trainer
from common.utils import preprocess, convert_one_hot, create_contexts_target

class SimpleCBOW:
    def __init__(self, vocab_size, hidden_size):
        V, H = vocab_size, hidden_size

        # 初始化权重
        W_in = 0.01 * np.random.randn(V, H).astype('f')
        W_out = 0.01 * np.random.randn(H, V).astype('f')

        #生成层
        self.in_layer0 = MatMul(W_in)
        self.in_layer1 = MatMul(W_in)
        self.out_layer = MatMul(W_out)
        self.loss_layer = SoftmaxWithLoss()

        # 将所有权重和梯度整理到列表中
        layers = [self.in_layer0, self.in_layer1, self.out_layer]
        self.params, self.grads = [], []
        for layer in layers:
            self.params += layer.params
            self.grads += layer.grads

        # 将单词的分布式表示设置为成员变量
        self.word_vecs = W_in 

    def predict(self, contexts):
        h0 = self.in_layer0.forward(contexts[:, 0])
        h1 = self.in_layer1.forward(contexts[:, 1])
        h = (h0 + h1) * 0.5
        score = self.out_layer.forward(h)
        return score
    
    def forward(self, contexts, target):
        h0 = self.in_layer0.forward(contexts[:, 0])
        h1 = self.in_layer1.forward(contexts[:, 1])
        h = (h0 + h1) * 0.5
        score = self.out_layer.forward(h)
        loss = self.loss_layer.forward(score, target)
        return loss 

    def backward(self, dout=1):
        ds = self.loss_layer.backward(dout)
        da = self.out_layer.backward(ds)
        da *= 0.5
        self.in_layer1.backward(da)
        self.in_layer0.backward(da)
        return None


window_size = 1
hidden_size = 5
batch_size = 3
max_epoch = 1000


text = 'You say goodbye and I say hello.'
corpus, word_to_id, id_to_word = preprocess(text)
contexts, target = create_contexts_target(corpus, window_size=1)
vocab_size = len(word_to_id)
target_one_hot = convert_one_hot(target, vocab_size)
contexts_one_hot = convert_one_hot(contexts, vocab_size)

model = SimpleCBOW(vocab_size, hidden_size)
opimizer = Adam()
trainer = Trainer(model, opimizer)
trainer.fit(contexts_one_hot, target_one_hot, max_epoch, batch_size)
trainer.plot()

logits = model.predict(contexts_one_hot)
result = np.argmax(logits, axis=1)
for i in range(len(contexts)):
    print(id_to_word[contexts[i][0]] + " _ " + id_to_word[contexts[i][1]] + ": " + id_to_word[result[i]])