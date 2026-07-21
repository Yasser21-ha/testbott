import os
import json
import sqlite3
import torch
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer, util

# =========================================================================
# إعدادات الصفحة وجماليات الواجهة
# =========================================================================
st.set_page_config(page_title="مساعد شؤون الحج الذكي", page_icon="🕋", layout="centered")

# تعيين النماذج المخزنة مؤقتاً لضمان السرعة وعدم التكرار عند كل ضغطة زر
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    return embedder

embedder = load_models()
OLLAMA_MODEL = "llama3.2:1b" 
OLLAMA_URL = "http://localhost:11434/api/generate"
DB_FILE = "hajj_knowledge_base.db"

# =========================================================================
# إدارة قاعدة البيانات (SQLite)
# =========================================================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS categories (label TEXT PRIMARY KEY, answer TEXT)
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT, question TEXT UNIQUE,
            FOREIGN KEY (label) REFERENCES categories (label)
        )
    ''')
    conn.commit()
    cursor.execute("SELECT COUNT(*) FROM categories")
    if cursor.fetchone()[0] == 0:
        seed_initial_data(cursor)
        conn.commit()
    conn.close()

def seed_initial_data(cursor):
    initial_kb = {
        "تسجيل قرعة الحج": {
            "questions": ["متى يبدأ التسجيل في قرعة الحج؟", "وقتاش تبدا تسجيلات الحج؟", "كيفاش نسجل في قرعة الحج؟", "سيت التسجيل"],
            "answer": "تتم عملية التسجيل في قرعة الحج عبر طريقتين رسميتين:\n1. البوابة الإلكترونية الرسمية لوزارة الداخلية (الدفتر الإلكتروني).\n2. التوجه مباشرة إلى مصالح البلدية المختصة لطلب التسجيل حضورياً."
        },
        "شروط السن والمحرم": {
            "questions": ["شروط السن للمحرم", "يما في عمرها 42 سنة لازم محرم؟", "هل المحرم إجباري للنساء؟", "السن القانوني للحج"],
            "answer": "📌 الشروط الأساسية للمشاركة:\n- السن: لا يقل عن 19 سنة كاملة يوم التسجيل.\n- المحرم الشرعي: إجباري ومثبت للمرأة التي يقل عمرها عن 45 سنة، ويشترط تسجيلهما معاً في نفس البلدية."
        },
        "الملف الإداري وجواز السفر": {
            "questions": ["واش من دوكيمون نوجد؟", "الباسبور شحال لازم يكون فيه؟", "ما هو الملف الإداري؟", "وثائق الحج"],
            "answer": "📌 يتكون الملف الإداري للفائزين في القرعة من:\n1. شهادة الفوز في قرعة الحج.\n2. جواز سفر بيومتري بصلاحية لا تقل عن 6 أشهر.\n3. نسخة من بطاقة التعريف الوطنية وصور شمسية بخلفية بيضاء."
        },
        "تكلفة الحج والمدفوعات": {
            "questions": ["شحال يسوى الحج السنا؟", "وين نقدر ندير الفيرمون؟", "سعر الحج", "وين نخلص الحج؟"],
            "answer": "📌 يتم دفع تكلفة الحج الإجمالية المعتمدة رسمياً حصرياً عبر فروع بنك الجزائر المعينة.\n\n⚠️ بعد الدفع، يستلم الحاج 'وصل الدفع' لاستكمال بقية الإجراءات."
        },
        "الجانب الصحي والتلقيحات": {
            "questions": ["واش هوما لي فاكسان لي لازم نديروهم؟", "هل لازم نفوت على الطبيب؟", "الدفتر الصحي الأصفر", "اللجنة الطبية"],
            "answer": "📌 الإجراءات الطبية الإلزامية تشمل:\n1. خضوع الحاج للفحص الطبي الشامل أمام اللجنة الطبية الولائية.\n2. أخذ التلقيحات الإجبارية المقررة (مثل لقاح التهاب السحايا والأنفلونزا الموسمية).\n3. الحصول على 'الدفتر الصحي الأصفر' مختوماً."
        },
        "منحة الحج والعملة الصعبة": {
            "questions": ["وين نقدر نصرف الدراهم؟", "كيفاش ندي 1000 دولار تاعي؟", "منحة الصرف للحجاج", "الدولار تاع الحج"],
            "answer": "📌 يستفيد كل حاج فائز بالقرعة من منحة حج مالية رسمية محددة بالعملة الصعبة.\n\n📌 يتم استلام هذه المنحة حصرياً على مستوى بنك المطار الدولي عند المغادرة."
        }
    }
    for label, data in initial_kb.items():
        cursor.execute("INSERT OR REPLACE INTO categories (label, answer) VALUES (?, ?)", (label, data["answer"]))
        for q in data["questions"]:
            cursor.execute("INSERT OR IGNORE INTO questions (label, question) VALUES (?, ?)", (label, q))

# =========================================================================
# محرك البحث الدلالي والـ RAG
# =========================================================================
class EnterpriseRetrievalEngine:
    def __init__(self):
        self.load_and_encode_all()

    def load_and_encode_all(self):
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("SELECT question, label FROM questions")
        rows = cursor.fetchall()
        conn.close()
        if rows:
            self.questions_list = [r[0] for r in rows]
            self.labels_list = [r[1] for r in rows]
            self.embeddings = embedder.encode(self.questions_list, convert_to_tensor=True)
        else:
            self.questions_list, self.labels_list, self.embeddings = [], [], None

    def add_new_question_live(self, question, label):
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO questions (label, question) VALUES (?, ?)", (label, question))
            conn.commit()
            self.questions_list.append(question)
            self.labels_list.append(label)
            new_emb = embedder.encode(question, convert_to_tensor=True).unsqueeze(0)
            self.embeddings = torch.cat((self.embeddings, new_emb), dim=0) if self.embeddings is not None else new_emb
        except sqlite3.IntegrityError:
            pass
        finally:
            conn.close()

    def retrieve_context(self, query):
        if self.embeddings is None or len(self.questions_list) == 0:
            return None, None, 0.0
        query_emb = embedder.encode(query, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_emb, self.embeddings)[0]
        top_idx = cos_scores.argmax().item()
        score = cos_scores[top_idx].item()
        chosen_label = self.labels_list[top_idx]
        
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("SELECT answer FROM categories WHERE label = ?", (chosen_label,))
        answer = cursor.fetchone()[0]
        conn.close()
        return answer, chosen_label, score

def generate_ollama_rag(query, context):
    prompt_content = (
        "<|system|>\nأنت مستشار معلومات رسمي للحج. اكتب الحلول المتاحة في السياق المرفق أدناه فقط في نقاط واضحة ومباشرة بالعربية الفصحى.\n"
        "تحذير: ممنوع تكرار كلمات سؤال المستخدم وممنوع استخدام لغات أجنبية.\n"
        f"<|user|>\nالسياق المرفق:\n{context}\n\n<|assistant|>\n"
    )
    try:
        response = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "prompt": prompt_content, "stream": False, "options": {"temperature": 0.1, "repeat_penalty": 1.3}}, timeout=30)
        if response.status_code == 200:
            return response.json()['response'].strip()
    except:
        pass
    return context

# =========================================================================
# تشغيل التطبيق والواجهة الرسومية
# =========================================================================
init_db()
engine = EnterpriseRetrievalEngine()

st.title("🕋 النظام الذكي لإرشاد الحجاج")
st.write("مرحباً بك في نظام الفحص والتقييم. اكتب سؤالك بالدّارجة أو الفصحى لتلقي الإجابة الرسمية فوراً.")

# إعداد ذاكرة الجلسة لعرض نظام الشات
if "messages" not in st.session_state:
    st.session_state.messages = []

# عرض المحادثات السابقة
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# استقبال أسئلة المستخدم
if user_query := st.chat_input("اكتب سؤالك هنا... (مثال: واش هوما لي فاكسان لي لازم نديروهم؟)"):
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # معالجة السؤال واستخراج الإجابة
    context, label, score = engine.retrieve_context(user_query)
    
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        if score > 0.60:
            # استرجاع آمن ومباشر
            final_response = context
            st.caption(f"✨ [استرجاع رسمي مباشر بنسبة تطابق دلالي: {score:.2f}]")
        elif score > 0.45:
            # التعلم التلقائي والـ RAG
            engine.add_new_question_live(user_query, label)
            st.caption(f"⚙️ [تم ربط التعبير الجديد تلقائياً بالفئة: '{label}' بنسبة: {score:.2f}]")
            final_response = generate_ollama_rag(user_query, context)
        else:
            final_response = "⚠️ لم يتم العثور على إجابة رسمية مطابقة في قاعدة البيانات الحالية لهذا السؤال."
            
        response_placeholder.markdown(final_response)
        st.session_state.messages.append({"role": "assistant", "content": final_response})
