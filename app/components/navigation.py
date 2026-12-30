"""Navigation component for GraphiSense sidebar."""

import streamlit as st


def render_sidebar() -> str:
    """Render the sidebar navigation and return the selected section."""
    with st.sidebar:
        nav_options = [
            "Modelling",
            "Methodology",
            "RF vs CNN Comparison",
            "Preprocessing",
            "Repository Info",
            "About Dysgraphia",
        ]

        st.markdown(
            """
            <div class="gs-brand">
                <span class="gs-brand-mark">GS</span>
                <div>
                    <strong>GraphiSense</strong>
                    <small>Research workspace</small>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="gs-nav-label">Workspace</div>', unsafe_allow_html=True)
        selected_nav = st.radio(
            "Select section",
            options=nav_options,
            index=0,
            label_visibility="collapsed",
            key="gs_nav",
        )

    return selected_nav