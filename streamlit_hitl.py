import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import Command
from chatbot_with_hitl import chatbot

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# -------------------------------
# CUSTOM CSS FOR BEAUTIFUL UI
# -------------------------------
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.chat-container {
    border-radius: 15px;
    padding: 10px;
    background: white;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}

.user-msg {
    background: #2563eb;
    color: white;
    padding: 12px 16px;
    border-radius: 15px;
    margin: 8px 0;
    text-align: right;
}

.bot-msg {
    background: #e2e8f0;
    color: black;
    padding: 12px 16px;
    border-radius: 15px;
    margin: 8px 0;
}

.hitl-box {
    background: #fef3c7;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #f59e0b;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# SESSION STATE INIT
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "demo-thread"

if "waiting_for_hitl" not in st.session_state:
    st.session_state.waiting_for_hitl = False

if "hitl_prompt" not in st.session_state:
    st.session_state.hitl_prompt = ""

# -------------------------------
# HEADER
# -------------------------------
st.title("🤖 AI Chatbot")
st.caption("Powered by LangGraph + Streamlit")

# -------------------------------
# DISPLAY CHAT HISTORY
# -------------------------------
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]

    with st.chat_message(role):
        st.markdown(content)

# -------------------------------
# HANDLE NORMAL USER INPUT
# -------------------------------
if not st.session_state.waiting_for_hitl:
    user_input = st.chat_input("Type your message...")

    if user_input:
        # Show user message
        st.session_state.messages.append(
            {"role": "user", "content": user_input}
        )

        with st.chat_message("user"):
            st.markdown(user_input)

        # Build state
        state = {
            "messages": [HumanMessage(content=user_input)]
        }

        # Invoke graph
        result = chatbot.invoke(
            state,
            config={
                "configurable": {
                    "thread_id": st.session_state.thread_id
                }
            }
        )

        interrupts = result.get("__interrupt__", [])

        # Handle HITL
        if interrupts:
            prompt_to_human = interrupts[0].value
            st.session_state.waiting_for_hitl = True
            st.session_state.hitl_prompt = prompt_to_human

        else:
            bot_reply = result["messages"][-1].content

            st.session_state.messages.append(
                {"role": "assistant", "content": bot_reply}
            )

            with st.chat_message("assistant"):
                st.markdown(bot_reply)

# -------------------------------
# HANDLE HITL DECISION
# -------------------------------
if st.session_state.waiting_for_hitl:
    st.markdown(
        f"""
        <div class="hitl-box">
            <b>Human Approval Needed:</b><br>
            {st.session_state.hitl_prompt}
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Yes"):
            decision = "yes"

            result = chatbot.invoke(
                Command(resume=decision),
                config={
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                }
            )

            bot_reply = result["messages"][-1].content

            st.session_state.messages.append(
                {"role": "assistant", "content": bot_reply}
            )

            st.session_state.waiting_for_hitl = False
            st.rerun()

    with col2:
        if st.button("❌ No"):
            decision = "no"

            result = chatbot.invoke(
                Command(resume=decision),
                config={
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                }
            )

            bot_reply = result["messages"][-1].content

            st.session_state.messages.append(
                {"role": "assistant", "content": bot_reply}
            )

            st.session_state.waiting_for_hitl = False
            st.rerun()