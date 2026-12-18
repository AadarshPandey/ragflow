"""Reusable sidebar authentication widget for Streamlit pages."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIClient, APIError


def require_auth() -> APIClient:
    """Render sidebar login/logout state and halt page execution if unauthenticated."""
    token = st.session_state.get("access_token")
    user = st.session_state.get("current_user")

    with st.sidebar:
        if token and user:
            st.success(f"Signed in as **{user['email']}** (`{user['role']}`)")
            if st.button("Sign out", use_container_width=True):
                st.session_state.pop("access_token", None)
                st.session_state.pop("current_user", None)
                st.rerun()
            return APIClient(token=token)

        st.subheader("Sign In")
        tab_login, tab_reg = st.tabs(["Login", "Register"])

        with tab_login, st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                try:
                    data = APIClient().login(email, password)
                    st.session_state["access_token"] = data["access_token"]
                    st.session_state["current_user"] = data["user"]
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")

        with tab_reg, st.form("register_form"):
            reg_email = st.text_input("Email", key="reg_email")
            reg_name = st.text_input("Full Name", key="reg_name")
            reg_pw = st.text_input("Password (min 8 chars)", type="password", key="reg_pw")
            reg_sub = st.form_submit_button("Create Account", use_container_width=True)
            if reg_sub:
                try:
                    APIClient().register(reg_email, reg_pw, reg_name or None)
                    st.success("Account created! Switch to Login to sign in.")
                except APIError as exc:
                    st.error(exc.message)
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")

    st.warning("Please sign in from the sidebar to continue.")
    st.stop()
