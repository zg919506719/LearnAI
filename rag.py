# 检索增强生成 向量/相似
# 检索模块
# 生成模块
# pip install langchain-text-splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 需要搜集企业知识 样本数据
# split chunks
# chunk item ->vector 向量数据库

# 按照标点符号来切分
# 按照固定字符数来切分
def split_by_fixed_char_count(text, count):
    # result = []
    # for i in range(0, len(sentences), count):
    #     result.append(sentences[i:i+count])
    return [text[i:i + count] for i in range(0, len(text), count)]


# 递归切分
def split_by_recursive_char(text):
    #按照长度拆分 重叠的窗口
    splitter=RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=5, separators=["", "\n", "\n\n", "。", "?", "!"])
    return splitter.split_text(text)


def test(text):
    print(len(text))
    chunks = split_by_recursive_char(text)
    # chunks = split_by_fixed_char_count(text, 100)
    # 添加索引
    for i, chunk in enumerate(chunks):
        print(f"块 {i + 1}: {len(chunk)}：{chunk}")
    print('-' * 100)


if __name__ == '__main__':
    data = '''
    Temperature：简单来说，temperature 的参数值越小，模型就会返回越确定的一个结果。如果调高该参数值，大语言模型可能会返回更随机的结果，也就是说这可能会带来更多样化或更具创造性的产出。（调小temperature）实质上，你是在增加其他可能的 token 的权重。在实际应用方面，对于质量保障（QA）等任务，我们可以设置更低的 temperature 值，以促使模型基于事实返回更真实和简洁的结果。 对于诗歌生成或其他创造性任务，适度地调高 temperature 参数值可能会更好。
    '''
    test(data)
