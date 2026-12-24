from dotenv import load_dotenv

from plantpal.utils.config import config
from plantpal.vectordb.vector_store import load_store

load_dotenv()

store = load_store()
retriever = store.as_retriever(search_kwargs = {"k": config["retrieval"]["k"]})
