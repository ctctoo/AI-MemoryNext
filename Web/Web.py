from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
chatbot = MemoryEnhancedChatbot()

@app.route('/')
def index():
    return render_template('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_input = data.get('message', '')
    session_id = data.get('session_id', 'default_session')
    
    # 1. 调用你已有的记忆增强对话逻辑
    response = chatbot.chat(user_input, session_id)
    
    # 2. 获取这一轮对话真正触发的记忆（用于前端右侧显示）
    # 使用你之前定义的 search_memories 方法
    retrieved = chatbot.search_memories(user_input, limit=3)
    
    return jsonify({
        'response': response,
        'session_id': session_id,
        'memories': retrieved  # 将检索到的记忆碎片传给前端
    })


@app.route('/memories', methods=['GET'])
def get_memories():
    query = request.args.get('q', '')
    limit = int(request.args.get('limit', 10))
    
    memories = chatbot.search_memories(query, limit)
    
    return jsonify({
        'memories': memories,
        'count': len(memories)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
