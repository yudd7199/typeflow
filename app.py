# app.py
# TypeFlow - 智能文本处理工作台 + 免费资源库
# 支持身份：老师、博主、翻译、考生
# 内置 Project Gutenberg / Open Library / DOAJ 检索，Gutenberg 可一键导入全文
# API Key 优先从 secrets 读取，若无则显示输入框（便于本地测试）

import streamlit as st
import requests
import json
import re
import time
import sqlite3
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="TypeFlow - 文本处理工作台 + 资源库",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stTextArea textarea {
        font-size: 1rem;
        line-height: 1.5;
    }
    .result-box {
        background-color: #f9f9fb;
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #ff4b4b;
        margin-top: 0.5rem;
    }
    .type-badge {
        background-color: #e0e7ff;
        color: #1e3a8a;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# ---------- 数据库初始化 ----------
DB_PATH = "typeflow.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS resources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            external_id TEXT NOT NULL,
            title TEXT NOT NULL,
            author TEXT,
            description TEXT,
            subject TEXT,
            language TEXT DEFAULT 'en',
            url TEXT,
            cover_url TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(source, external_id)
        )
    ''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_title ON resources(title)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_author ON resources(author)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_subject ON resources(subject)')
    conn.commit()
    conn.close()

init_db()

# ---------- 预加载 Gutenberg 目录 ----------
@st.cache_data(ttl=86400)
def load_gutenberg_catalog():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM resources WHERE source='gutenberg'")
    count = c.fetchone()[0]
    if count > 0:
        conn.close()
        return count
    url = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
    with st.spinner("首次加载 Gutenberg 书目（约60MB），请稍候..."):
        try:
            df = pd.read_csv(url, encoding='utf-8')
            for _, row in df.iterrows():
                c.execute('''
                    INSERT OR IGNORE INTO resources 
                    (source, external_id, title, author, subject, language, url)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    'gutenberg',
                    str(row['Text#']),
                    row['Title'],
                    row['Authors'] if pd.notna(row['Authors']) else '',
                    row['Subjects'] if pd.notna(row['Subjects']) else '',
                    row['Language'] if pd.notna(row['Language']) else 'en',
                    f"https://www.gutenberg.org/ebooks/{row['Text#']}"
                ))
            conn.commit()
            count = c.execute("SELECT COUNT(*) FROM resources WHERE source='gutenberg'").fetchone()[0]
            conn.close()
            return count
        except Exception as e:
            st.error(f"Gutenberg 目录加载失败: {e}")
            conn.close()
            return 0

# ---------- 安全 JSON 解析 ----------
def safe_parse_json(raw: str) -> Dict[str, Any]:
    raw = re.sub(r'```json\s*', '', raw)
    raw = re.sub(r'```\s*', '', raw)
    match = re.search(r'(\{.*\})', raw, re.DOTALL)
    if not match:
        raise ValueError("未找到有效的 JSON 对象")
    json_str = match.group(1)
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        json_str = re.sub(r',\s*}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)
        json_str = json_str.replace("'", '"')
        return json.loads(json_str)

# ---------- 调用 DeepSeek API（带重试）----------
def call_llm_with_retry(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 2500,
    retries: int = 2
) -> str:
    # 优先从 secrets 获取 API Key
    api_key = st.secrets.get("DEEPSEEK_API_KEY")
    # 如果 secrets 中没有，且 session_state 中有用户输入的（本地测试备用），则使用
    if not api_key and "user_api_key" in st.session_state and st.session_state.user_api_key:
        api_key = st.session_state.user_api_key
    
    if not api_key:
        # 本地测试时，让用户在页面输入（但不推荐生产环境）
        api_key = st.text_input("请输入 DeepSeek API Key（临时）", type="password", key="temp_api_input")
        if not api_key:
            st.error("❌ 缺少 API Key，请配置 secrets 或输入临时 Key")
            st.stop()
        else:
            st.session_state.user_api_key = api_key
    
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"}
    }
    last_exception = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=45)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            last_exception = e
            if attempt < retries:
                time.sleep(2)
                continue
            else:
                raise Exception(f"API 调用失败（已重试 {retries} 次）: {str(e)}")
    raise last_exception

# ---------- 核心处理函数 ----------
def process_text(text: str, role: str) -> Dict[str, Any]:
    role_prompts = {
        "teacher": """你是一位经验丰富的英语老师。请根据文本类型，输出以下四个部分（必须使用 Markdown 标题）：
### 词汇难点
列出 3-6 个重点词汇/短语，每个包含：单词、中文释义、简单解释（一句话）。
### 结构导图
使用文本树形图或 Mermaid 风格（如 ``` 树形图 ```）展示文本逻辑结构。
### 课堂提问
设计三个层次的问题：基础（事实）、推断（逻辑）、拓展（联系现实）。
### 作业建议
给出一个可操作的课后作业（100字以内）。""",
        "blogger": """你是一位阅读分享博主，擅长将文本转化为吸引人的短视频脚本和图文笔记。请输出：
### 短视频脚本（30秒）
分镜头描述（画面+旁白+字幕），开头要有强烈钩子。
### 图文笔记文案（小红书风格）
包含标题、正文（分段）、标签（#主题），语言活泼，多用 emoji。
### 金句卡
从原文中提取 1-2 句最打动人心的句子，并附上一句个人感悟。""",
        "translator": """你是一位专业译者。请输出：
### 翻译策略
判断采用归化还是异化，并说明理由（50字内）。
### 文化负载词处理
列出 2-4 个需要特殊处理的词语，给出建议译法（可直接意译或加注）。
### 试译段落
翻译原文的前 2-3 句话（保持风格一致）。
### 注意事项
提醒 1-2 个翻译中的陷阱（如长句拆分、被动语态）。""",
        "test_taker": """你是一位雅思/托福备考专家。请输出：
### 文本类型分析
说明本文属于哪种类型（六选一），并给出 3 个判断信号词。
### 考点预测
列出可能出现的 2-3 种题型（如细节匹配、态度判断、段落标题）。
### 阅读策略
建议阅读时应该划出哪些关键信息（具体到词类，如数字、转折词）。
### 时间分配
给出粗略用时建议（例如：2分钟通读，3分钟答题）。"""
    }
    system_prompt = f"""你是一个专业的英语文本处理助手。你的任务是：
1. 判断用户提供的英文文本的主导类型（六选一）：Narrative, Expository, Argumentative, Procedural, Descriptive, Interactional。
2. 根据用户选择的身份（{role}），按以下要求输出成果。

{role_prompts.get(role, role_prompts['teacher'])}

请严格按照 JSON 格式输出，结构如下：
{{
    "text_type": "类型名称",
    "reasoning": "判断依据：列举原文中的 2-3 个关键信号（如时间词、因果连词、第一人称等）",
    "result": {{
        "output": "根据上述指定格式生成的完整内容（使用 Markdown）"
    }}
}}
注意：output 字段必须严格按照上面为该身份设定的章节格式输出，使用 Markdown 标题。"""
    user_prompt = f"""用户身份：{role}
需要处理的英文文本：
------------
{text}
------------
请分析文本类型，并生成对应身份的成果。"""
    try:
        raw_json = call_llm_with_retry(system_prompt, user_prompt)
        parsed = safe_parse_json(raw_json)
        parsed.setdefault("reasoning", "AI 未提供判断依据")
        parsed.setdefault("result", {}).setdefault("output", "生成失败，请重试。")
        return parsed
    except Exception as e:
        st.error(f"处理失败: {str(e)}")
        return {
            "text_type": "Error",
            "reasoning": "调用出错",
            "result": {"output": f"⚠️ 处理过程中出现错误：{str(e)}。请稍后重试或缩短文本长度。"}
        }

def check_text_length(text: str, max_chars: int = 8000) -> bool:
    if len(text) > max_chars:
        st.warning(f"⚠️ 文本长度 {len(text)} 字符，超过建议 {max_chars} 字符。可能影响生成质量或导致超时。建议截断至 6000 字符以内。")
        if st.button("仍然继续处理", key="force_continue"):
            return True
        return False
    return True

# ---------- 资源库相关函数 ----------
def search_local_resources(query: str, source: Optional[str] = None) -> List[Dict]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    sql = '''
        SELECT source, external_id, title, author, description, subject, url, cover_url
        FROM resources
        WHERE (title LIKE ? OR author LIKE ? OR subject LIKE ?)
    '''
    params = [f'%{query}%', f'%{query}%', f'%{query}%']
    if source:
        sql += " AND source = ?"
        params.append(source)
    sql += " LIMIT 30"
    c.execute(sql, params)
    rows = c.fetchall()
    conn.close()
    results = []
    for row in rows:
        results.append({
            'source': row[0],
            'external_id': row[1],
            'title': row[2],
            'author': row[3],
            'description': row[4] or '',
            'subject': row[5] or '',
            'url': row[6],
            'cover_url': row[7] or ''
        })
    return results

def search_openlibrary(query: str) -> List[Dict]:
    url = f"https://openlibrary.org/search.json?q={query}&limit=10"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        results = []
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        for doc in data.get('docs', []):
            ext_id = doc.get('key', '').replace('/works/', '')
            title = doc.get('title', '')
            author = ', '.join(doc.get('author_name', [])) if doc.get('author_name') else ''
            description = doc.get('first_sentence', [''])[0]
            subject = doc.get('subject', ['Unknown'])[0] if doc.get('subject') else ''
            url = f"https://openlibrary.org{doc.get('key', '')}"
            cover_url = f"https://covers.openlibrary.org/b/id/{doc.get('cover_i', '')}-M.jpg" if doc.get('cover_i') else ''
            c.execute('''
                INSERT OR IGNORE INTO resources 
                (source, external_id, title, author, description, subject, url, cover_url)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', ('openlibrary', ext_id, title, author, description[:500], subject, url, cover_url))
            results.append({
                'source': 'openlibrary',
                'external_id': ext_id,
                'title': title,
                'author': author,
                'description': description[:500],
                'subject': subject,
                'url': url,
                'cover_url': cover_url
            })
        conn.commit()
        conn.close()
        return results
    except Exception as e:
        st.warning(f"Open Library 搜索失败: {e}")
        return []

def search_doaj(query: str) -> List[Dict]:
    url = f"https://doaj.org/api/v1/search/articles/{query}?pageSize=10"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        results = []
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        for article in data.get('results', []):
            bib = article.get('bibjson', {})
            title = bib.get('title', '')
            author = ', '.join([a.get('name', '') for a in bib.get('author', [])])
            abstract = bib.get('abstract', '')
            doi = bib.get('identifier', {}).get('doi', '')
            url_article = bib.get('link', [{}])[0].get('url', '') if bib.get('link') else ''
            ext_id = doi or title.replace(' ', '_')
            c.execute('''
                INSERT OR IGNORE INTO resources 
                (source, external_id, title, author, description, subject, url)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', ('doaj', ext_id, title, author, abstract[:1000], 'Open Access', url_article))
            results.append({
                'source': 'doaj',
                'external_id': ext_id,
                'title': title,
                'author': author,
                'description': abstract[:500],
                'subject': 'Open Access',
                'url': url_article,
                'cover_url': ''
            })
        conn.commit()
        conn.close()
        return results
    except Exception as e:
        st.warning(f"DOAJ 搜索失败: {e}")
        return []

def fetch_gutenberg_text(book_id: str, max_chars: int = 15000) -> str:
    txt_url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
    try:
        resp = requests.get(txt_url, timeout=20)
        resp.encoding = 'utf-8'
        text = resp.text
        if "*** START OF THIS PROJECT GUTENBERG EBOOK" in text:
            text = text.split("*** START OF THIS PROJECT GUTENBERG EBOOK", 1)[1]
            text = text.split("*** END OF THIS PROJECT GUTENBERG EBOOK", 1)[0]
        return text[:max_chars]
    except Exception as e:
        return f"获取全文失败: {e}"

# ---------- 主界面 ----------
def main():
    if "processed" not in st.session_state:
        st.session_state.processed = False
    if "current_result" not in st.session_state:
        st.session_state.current_result = None
    if "detected_type" not in st.session_state:
        st.session_state.detected_type = None
    if "history" not in st.session_state:
        st.session_state.history = []
    if "imported_text" not in st.session_state:
        st.session_state.imported_text = ""

    st.title("📖 TypeFlow + 资源库")
    st.caption("智能文本处理工作台 · 内置 Gutenberg / Open Library / DOAJ 免费资源 · 根据身份生成专属成果")

    # 加载 Gutenberg 目录
    if 'gutenberg_loaded' not in st.session_state:
        with st.spinner("正在准备 Gutenberg 书目索引（仅首次需要下载）..."):
            count = load_gutenberg_catalog()
            st.session_state.gutenberg_loaded = count
            if count:
                st.success(f"✅ 已加载 {count} 本公版书籍")
            else:
                st.warning("Gutenberg 目录加载失败，将仅使用在线搜索")

    tab1, tab2 = st.tabs(["✍️ 文本处理", "📚 资源库"])

    # ==================== Tab 1: 文本处理 ====================
    with tab1:
        left_col, right_col = st.columns([1, 1.2], gap="medium")
        with left_col:
            st.subheader("📄 英文文本")
            default_text = st.session_state.imported_text if st.session_state.imported_text else ""
            user_text = st.text_area(
                "粘贴或输入英文：",
                height=350,
                value=default_text,
                placeholder="例如：\nHe was an old man who fished alone in a skiff in the Gulf Stream and he had gone eighty-four days now without taking a fish...",
                help="支持最多 8000 字符，建议 6000 以内"
            )
            if st.session_state.imported_text:
                st.session_state.imported_text = ""
            
            st.subheader("🎭 你的身份")
            role_map = {
                "👩‍🏫 老师": "teacher",
                "📸 博主": "blogger",
                "🌐 翻译": "translator",
                "📝 考生": "test_taker"
            }
            selected_role_label = st.radio(
                "选择身份",
                options=list(role_map.keys()),
                horizontal=True,
                label_visibility="collapsed"
            )
            selected_role = role_map[selected_role_label]
            process_button = st.button("✨ 智能处理", type="primary", use_container_width=True)
            if st.session_state.detected_type:
                st.markdown(f'<span class="type-badge">📌 上次判定：{st.session_state.detected_type}</span>', unsafe_allow_html=True)

        with right_col:
            st.subheader("📌 处理成果")
            result_placeholder = st.empty()
            if process_button and user_text.strip():
                if check_text_length(user_text):
                    with st.spinner("AI 正在分析文本类型并生成专属成果..."):
                        result_dict = process_text(user_text, selected_role)
                        st.session_state.detected_type = result_dict.get("text_type", "未知")
                        st.session_state.current_result = result_dict.get("result", {}).get("output", "无输出")
                        reasoning = result_dict.get("reasoning", "")
                        st.session_state.processed = True
                        st.session_state.history.insert(0, {
                            "time": time.strftime("%H:%M:%S"),
                            "role": selected_role_label,
                            "type": st.session_state.detected_type,
                            "preview": user_text[:80] + "..."
                        })
                        st.session_state.history = st.session_state.history[:5]
                        st.session_state.last_reasoning = reasoning
            
            if st.session_state.processed and st.session_state.current_result:
                with result_placeholder.container():
                    if hasattr(st.session_state, 'last_reasoning') and st.session_state.last_reasoning:
                        st.caption(f"🔍 判断依据：{st.session_state.last_reasoning}")
                    st.markdown(f'<div class="result-box">', unsafe_allow_html=True)
                    st.markdown(st.session_state.current_result)
                    st.markdown('</div>', unsafe_allow_html=True)
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("📋 复制成果", key="copy_result"):
                            st.code(st.session_state.current_result, language="markdown")
                            st.info("请手动复制上方内容")
                    with col2:
                        st.download_button(
                            label="📥 下载 Markdown",
                            data=st.session_state.current_result,
                            file_name=f"typeflow_{selected_role}_{int(time.time())}.md",
                            mime="text/markdown",
                            use_container_width=True
                        )
            elif process_button and not user_text.strip():
                st.error("请先输入英文文本")
        
        st.divider()
        with st.expander("📜 最近处理历史（当前会话）"):
            if st.session_state.history:
                for h in st.session_state.history:
                    st.markdown(f"**{h['time']}** · {h['role']} · 类型 `{h['type']}`")
                    st.caption(h['preview'])
            else:
                st.info("暂无历史，处理文本后自动显示。")

    # ==================== Tab 2: 资源库 ====================
    with tab2:
        st.subheader("🔍 搜索免费学习资源")
        col1, col2 = st.columns([3, 1])
        with col1:
            search_query = st.text_input("输入书名、作者或主题", placeholder="例如：Pride and Prejudice, Shakespeare, machine learning")
        with col2:
            source_filter = st.selectbox("来源", ["全部", "gutenberg", "openlibrary", "doaj"])
        search_btn = st.button("搜索资源", type="primary")
        
        if search_btn and search_query:
            results = []
            local = search_local_resources(search_query, source_filter if source_filter != "全部" else None)
            results.extend(local)
            if not local or st.checkbox("同时在线搜索（Open Library + DOAJ）"):
                if source_filter == "全部" or source_filter == "openlibrary":
                    ol_results = search_openlibrary(search_query)
                    existing_ids = {r['external_id'] for r in results}
                    for r in ol_results:
                        if r['external_id'] not in existing_ids:
                            results.append(r)
                            existing_ids.add(r['external_id'])
                if source_filter == "全部" or source_filter == "doaj":
                    doaj_results = search_doaj(search_query)
                    existing_ids = {r['external_id'] for r in results}
                    for r in doaj_results:
                        if r['external_id'] not in existing_ids:
                            results.append(r)
                            existing_ids.add(r['external_id'])
            
            if not results:
                st.warning("未找到相关资源")
            else:
                st.success(f"找到 {len(results)} 条结果")
                for res in results:
                    with st.container():
                        colA, colB = st.columns([1, 4])
                        with colA:
                            if res.get('cover_url'):
                                st.image(res['cover_url'], width=80)
                            else:
                                st.write("📖")
                        with colB:
                            st.markdown(f"**{res['title']}**")
                            st.caption(f"作者：{res['author'] or '未知'}  |  来源：{res['source']}")
                            if res['description']:
                                st.text(res['description'][:200] + "...")
                            col_btn1, col_btn2 = st.columns(2)
                            with col_btn1:
                                if st.button(f"📥 导入为文本", key=f"import_{res['source']}_{res['external_id']}"):
                                    if res['source'] == 'gutenberg':
                                        full_text = fetch_gutenberg_text(res['external_id'], max_chars=15000)
                                        if full_text.startswith("获取全文失败"):
                                            st.error(full_text)
                                        else:
                                            st.session_state.imported_text = full_text
                                            st.success("已导入 Gutenberg 全文，请切换至「文本处理」标签页查看并处理")
                                    else:
                                        st.info("该资源暂不支持自动导入全文，请点击下方链接访问原页面复制文本。")
                            with col_btn2:
                                if res['url']:
                                    st.markdown(f"[🔗 访问原文]({res['url']})", unsafe_allow_html=True)
                        st.divider()

if __name__ == "__main__":
    main()