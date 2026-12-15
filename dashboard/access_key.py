"""Resolve server credentials or an isolated browser-session fallback."""
import os
import streamlit as st
from dotenv import dotenv_values
from llmdrift.enterprise import ROOT

NAME = "MODELFIT_API_KEY"
SESSION = "_siliconflow_session_key"


def configured_key():
    key = os.getenv(NAME) or dotenv_values(ROOT / ".env").get(NAME)
    if not key:
        try:
            key = st.secrets.get(NAME) or st.secrets.get("SILICONFLOW_API_KEY")
            if not key:
                section = st.secrets.get("siliconflow", {})
                key = section.get(NAME) or section.get("api_key")
        except (FileNotFoundError, KeyError, AttributeError):
            return ""
    return key.strip() if isinstance(key, str) else ""


def current_key():
    return configured_key() or st.session_state.get(SESSION, "")


def key_ready():
    if configured_key():
        return True
    if st.session_state.get(SESSION):
        if st.button("清除本次会话密钥"):
            del st.session_state[SESSION]
            st.rerun()
        return True
    st.caption("请输入硅基流动密钥，仅供本次会话使用。密钥不会写入评测计划或版本快照。")
    with st.form("session_access", clear_on_submit=True):
        value = st.text_input("硅基流动 API Key", type="password").strip()
        if st.form_submit_button("本次会话使用"):
            if not value or any(c.isspace() for c in value) or not value.isascii() or not value.isprintable():
                st.error("请输入有效的密钥。")
            else:
                st.session_state[SESSION] = value
                st.rerun()
    return False
