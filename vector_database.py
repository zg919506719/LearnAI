# 存储和处理向量数据
# ANNS 近似最近邻搜索 局部敏感哈希 倒排文档 乘积量化 HNSW 更具distance大小排序进行查询
import os

# 向量化 指定model text-embedding-v4
import chromadb
import gradio
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

# 先open
# 初始化chromadb
# 本地数据持久化到磁盘中 链接大模型 dashscope.aliyuncs.com/compatible-model/v1

TEXT_MODEL = "text-embedding-v4"


# 负责和向量数据库打交道，接收文档转为向量，并保存到向量数据库中，然后根据需要从向量数据库中检索出最相似的记录
class MyVectorDBConnector:
    def __init__(self, collection_name):
        # 保存到内存
        # chroma_client = chromadb.Client(Settings(allow_reset=True))

        # 持久化到磁盘
        chroma_client = chromadb.PersistentClient(path="./chroma_data")
        # 为了演示，实际不需要每次reset
        # chroma_client.reset()

        # 创建
        self.collection = chroma_client.get_or_create_collection(name=collection_name,
                                                                 # l2,cosines,ip
                                                                 metadata={'hnsw:space': 'l2'})

        # 连接大模型的客户端
        load_dotenv()
        print(os.getenv("OPENAI_API_KEY"))
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                             base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

    # 向量化
    def get_embeddings(self, texts, model=TEXT_MODEL):
        '''分装OpenAI的Embedding模型接口'''
        data = self.client.embeddings.create(input=texts, model=model).data
        return [x.embedding for x in data]

    # 各个模型对文本条数有限制
    def get_embeddings_batch(self, texts, model=TEXT_MODEL, batch_size=10):
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_text = texts[i:i + batch_size]  # texts[0:10] texts[10:20]
            data = self.get_embeddings(batch_text, model)
            print(f"向量化{i}")
            all_embeddings.extend(data)
        return all_embeddings

    # 添加文档和向量
    def add_document(self, documents):
        embeddings = self.get_embeddings_batch(documents)
        # 原文 向量 id
        self.collection.add(embeddings=embeddings, documents=documents, ids=[f"id{i}" for i in range(len(documents))],
                            # metadata=[]
                            )
        print("collection count", self.collection.count())

    # 检索向量数据库，返回top_k个相似高的数据
    def search(self, query, top_k):
        '''        检索向量数据库
        :param query:用户查询
        :param top_k:查询出X个相似高的记录
        :return:
        '''
        results = self.collection.query(query_embeddings=self.get_embeddings_batch([query]), n_results=top_k)
        return results

    def search_more(self, query, top_k):
        results = self.collection.query(query_embeddings=self.get_embeddings_batch([query]), n_results=top_k
                                        , include=["embeddings", "documents", "distances"])
        return results


vector_db = MyVectorDBConnector("demo")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")


def cmd_completion(message):
    messages = [{"role": "user", "content": message}]
    try:
        response = client.chat.completions.create(model="qwen-plus", messages=messages
                                                  , temperature=0  # 0表示随机性最小
                                                  , stream=False)
        return response.choices[0].message.content
    except Exception as e:
        return f"{e}"


def cmd_show():
    # 创建个向量数据库
    user_query = "主角是谁，讲了什么故事"
    results = vector_db.search(user_query, 5)
    # 查出来的相关文档
    contents = '\n'.join(results['documents'][0])
    # print(contents)
    # llm
    prompt = f'''
        你是一个问答机器人。
        你的任务是根据下述给定的已知信息回答用户问题。
        确保你的回复完全依据下述已知信息。
        不要编造答案。如果下述已知信息不足以回答用户的问题，请直接回复"我无法回答您的问题"

        已知信息:{contents}


        用户问:{user_query}

        请用中文回答用户问题。
        '''
    response = cmd_completion(prompt)
    print(response)


def learn_data():
    # 加载文档 读取数据
    with open("testData/test.txt", 'r', encoding='utf-8') as f:
        content = f.read()
    print(len(content))

    print("创建成功")
    # 切分文档
    splitter = RecursiveCharacterTextSplitter(chunk_size=500  # 分割长度
                                              , chunk_overlap=50  # 重叠长度
                                              , separators=["\n\n", "\n", "。", "?", ""], )

    chunks = splitter.split_text(content)
    print(f"分割完成，共{len(chunks)}条")
    print("正在添加")
    vector_db.add_document(chunks)
    print("添加完成")


def get_completion(message, history=None):
    user_query = message
    results = vector_db.search(user_query, 5)
    contents = '\n'.join(results['documents'][0])
    prompt = f'''
        你是一个问答机器人。
        你的任务是根据下述给定的已知信息回答用户问题。
        确保你的回复完全依据下述已知信息。
        不要编造答案。如果下述已知信息不足以回答用户的问题，请直接回复"我无法回答您的问题"

        已知信息:{contents}


        用户问:{user_query}

        请用中文回答用户问题。
        '''

    messages = [{"role": "user", "content": prompt}]

    try:
        response = client.chat.completions.create(model="qwen-plus", messages=messages
                                                  , temperature=0  # 0表示随机性最小
                                                  , stream=False)
        return response.choices[0].message.content
    except Exception as e:
        return f"{e}"


if __name__ == '__main__':
    demo = gradio.ChatInterface(fn=get_completion, title="Learn AI", description="RAG 聊天", examples=["你好"])
    demo.launch(theme=gradio.themes.Soft())
