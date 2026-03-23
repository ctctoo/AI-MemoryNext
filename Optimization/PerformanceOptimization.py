# 使用异步处理
import asyncio
import aiohttp

async def async_chat(user_input: str):
    # 异步检索记忆
    memories = await asyncio.to_thread(
        chatbot.retrieval_system.retrieve_relevant_memories, 
        user_input
    )
    
    # 异步调用vLLM
    async with aiohttp.ClientSession() as session:
        async with session.post(
            chatbot.vllm_endpoint,
            json={"messages": messages}
        ) as response:
            return await response.json()
