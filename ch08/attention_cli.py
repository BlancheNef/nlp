import argparse
from pathlib import Path

import numpy as np

from common.funtions import softmax
from dataset import sequence

from .attention_seq2seq import AttentionSeq2Seq


def top_characters(logits, id_to_char):
    """返回每一步概率最高的五个字符，概率仍基于完整词表。"""
    probabilities = softmax(np.stack(logits))
    return [
        [(id_to_char[idx], float(row[idx])) for idx in np.argsort(-row, kind='stable')[:5]]
        for row in probabilities
    ]


def save_heatmap(path, date_text, padded, prediction, weights):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    # 权重按模型的倒序输入排列，画图时将列翻回阅读顺序。
    weights = np.stack(weights)[:, ::-1]
    figure = Figure(figsize=(10, 4.4), layout='constrained')
    axes = figure.subplots()
    heatmap = axes.imshow(weights, aspect='auto', cmap='YlGnBu', vmin=0, vmax=1,
                          interpolation='nearest')
    axes.set_title(f'Attention  |  {date_text} → {prediction}', pad=14)
    axes.set_xticks(range(len(padded)), list(padded.replace(' ', '·')),
                    fontfamily='monospace')
    axes.set_yticks(range(len(prediction)), list(prediction), fontfamily='monospace')
    axes.set_xlabel('Input characters (· = space)')
    axes.set_ylabel('Generated characters')
    axes.tick_params(length=0, pad=6)
    if len(date_text) < len(padded):
        axes.axvline(len(date_text) - 0.5, color='#6b7280', linestyle='--', linewidth=1)

    figure.colorbar(heatmap, ax=axes, label='Attention weight',
                    ticks=np.linspace(0, 1, 6), format=PercentFormatter(1))
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description='用 AttentionSeq2Seq 转换日期')
    parser.add_argument('--heatmap', type=Path, metavar='PATH.png',
                        help='将最近一次预测的注意力热力图保存到指定 PNG')
    parser.add_argument('--top5', action='store_true', help='显示每一步概率最高的五个字符')
    args = parser.parse_args()
    if args.heatmap is not None and args.heatmap.suffix.lower() != '.png':
        parser.error('--heatmap 需要一个 .png 文件路径')

    checkpoint = Path(__file__).resolve().parents[1] / 'AttentionSeq2Seq.pkl'
    if not checkpoint.is_file():
        raise SystemExit(f'找不到模型权重：{checkpoint}')

    data = sequence.load_data('date.txt')
    if data is None:
        raise SystemExit('需要 dataset/date.txt 来恢复训练时的字符词表。')
    (x_train, t_train), _ = data
    char_to_id, id_to_char = sequence.get_vocab()
    input_length = x_train.shape[1]
    output_length = t_train.shape[1] - 1  # 去掉答案开头的起始符。
    start_id = char_to_id['_']

    model = AttentionSeq2Seq(len(char_to_id), wordvec_size=16, hidden_size=256)
    model.load_params(str(checkpoint))

    print('日期转换模型。输入英文或数字日期，例如 September 27, 1994 或 2/10/93。')
    print('输入 exit 或 quit 退出。')
    while True:
        try:
            date_text = input('日期 > ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if date_text.lower() in ('exit', 'quit'):
            break
        if not date_text:
            continue
        if len(date_text) > input_length:
            print(f'日期最多可输入 {input_length} 个字符。')
            continue

        unknown_chars = sorted(set(date_text).difference(char_to_id))
        if unknown_chars:
            print(f'词表不支持这些字符：{", ".join(repr(char) for char in unknown_chars)}')
            continue

        # 与训练一致，先在右侧补空格，再翻转输入。
        padded = date_text.ljust(input_length)
        question = np.array([[char_to_id[char] for char in reversed(padded)]])
        predicted_ids = model.generate(question, start_id, output_length)
        prediction = ''.join(id_to_char[char_id] for char_id in predicted_ids)
        print('模型输出：' + prediction)
        if args.top5:
            for step, candidates in enumerate(top_characters(model.decoder.generation_logits,
                                                              id_to_char), start=1):
                scores = '  '.join(f'{char!r} {probability:.2%}' for char, probability in candidates)
                print(f'第 {step:2d} 步  {scores}')
        if args.heatmap is not None:
            try:
                save_heatmap(args.heatmap, date_text, padded, prediction,
                             model.decoder.generation_attention)
            except OSError as exc:
                print(f'无法保存热力图：{exc}')
            else:
                print(f'热力图已保存：{args.heatmap}')


if __name__ == '__main__':
    main()
