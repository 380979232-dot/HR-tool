import json
import re
from io import BytesIO

import pandas as pd
import pdfplumber
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="简历与面试分析助手", page_icon="📋", layout="wide")

SYSTEM_PROMPT = """你是一位资深 HR 招聘专家。请根据岗位 JD 对候选人材料（简历或面试录音记录）进行客观、专业的评估。

请严格以 JSON 格式返回，不要包含任何其他文字或 markdown 代码块：
{
  "score": 0-100 的整数,
  "strengths": "核心优势，2-4 句话",
  "weaknesses": "主要劣势或风险点，2-4 句话",
  "interview_suggestions": "面试建议或后续跟进建议，2-4 句话"
}

评分标准：
- 90-100：高度匹配，强烈推荐
- 75-89：较好匹配，值得推进
- 60-74：部分匹配，可酌情考虑
- 40-59：匹配度一般，需谨慎
- 0-39：基本不匹配"""


def extract_pdf_text(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


def extract_audio_text(client: OpenAI, file_bytes: bytes, filename: str) -> str:
    """调用 OpenAI Whisper 模型将音频转写为文本"""
    audio_file = BytesIO(file_bytes)
    audio_file.name = filename  # OpenAI API 需要识别文件后缀
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file
    )
    return transcript.text


def parse_ai_response(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

    data = json.loads(content)
    score = int(data.get("score", 0))
    score = max(0, min(100, score))

    return {
        "score": score,
        "strengths": str(data.get("strengths", "")).strip(),
        "weaknesses": str(data.get("weaknesses", "")).strip(),
        "interview_suggestions": str(data.get("interview_suggestions", "")).strip(),
    }


def analyze_resume(client: OpenAI, jd: str, content_text: str, model: str = "gpt-4o-mini") -> dict:
    user_prompt = f"""## 岗位 JD
{jd}

## 候选人材料（简历或面试录音转写）
{content_text[:12000]}"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
    )

    return parse_ai_response(response.choices[0].message.content)


def main():
    st.title("📋 本地招聘 · 简历与面试分析助手")
    st.caption("上传 PDF 简历或面试录音，基于岗位 JD 自动打分并生成评估报告")

    with st.sidebar:
        st.header("配置")
        # 已将明文 value 移除，改为安全的空白输入框
        api_key = st.text_input("OpenAI API Key", type="password")
    
        jd = st.text_area(
            "岗位 JD",
            height=280,
            placeholder="请粘贴岗位职责、任职要求、技能偏好等信息...",
        )
        model = st.selectbox("模型", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"], index=0)
        st.divider()
        st.markdown("**使用说明**")
        st.markdown(
            "1. 填写 API Key 与 JD\n"
            "2. 上传 PDF 简历或音频文件（支持 mp3, wav, m4a 等）\n"
            "3. 点击「开始分析」查看结果"
        )

    uploaded_files = st.file_uploader(
        "上传材料（PDF / MP3 / WAV / M4A）",
        type=["pdf", "mp3", "wav", "m4a", "ogg", "flac"],
        accept_multiple_files=True,
    )

    start = st.button("开始分析", type="primary", disabled=not uploaded_files)

    if not start:
        return

    if not api_key:
        st.error("请在左侧边栏填写 OpenAI API Key。")
        return

    if not jd.strip():
        st.error("请在左侧边栏填写岗位 JD。")
        return

    client = OpenAI(api_key=api_key)
    results = []
    progress = st.progress(0, text="准备中...")
    status = st.empty()

    for idx, uploaded_file in enumerate(uploaded_files):
        filename = uploaded_file.name
        status.info(f"正在处理：{filename}（{idx + 1}/{len(uploaded_files)}）")

        try:
            # 判断文件类型并提取文本
            if filename.lower().endswith('.pdf'):
                content_text = extract_pdf_text(uploaded_file.getvalue())
                error_msg = "无法从 PDF 中提取文本，请检查文件是否为扫描件或加密 PDF。"
            else:
                status.info(f"正在转录音频（可能需要几分钟）：{filename}...")
                content_text = extract_audio_text(client, uploaded_file.getvalue(), filename)
                error_msg = "无法从音频中提取文本，请检查音频文件是否损坏或无声音。"

            if not content_text:
                results.append(
                    {
                        "文件名": filename,
                        "匹配分数": None,
                        "核心优势": "",
                        "主要劣势": error_msg,
                        "面试建议": "",
                    }
                )
            else:
                status.info(f"正在分析文本：{filename}...")
                analysis = analyze_resume(client, jd, content_text, model=model)
                results.append(
                    {
                        "文件名": filename,
                        "匹配分数": analysis["score"],
                        "核心优势": analysis["strengths"],
                        "主要劣势": analysis["weaknesses"],
                        "面试建议": analysis["interview_suggestions"],
                    }
                )
        except Exception as exc:
            results.append(
                {
                    "文件名": filename,
                    "匹配分数": None,
                    "核心优势": "",
                    "主要劣势": f"处理失败：{exc}",
                    "面试建议": "",
                }
            )

        progress.progress((idx + 1) / len(uploaded_files), text=f"已完成 {idx + 1}/{len(uploaded_files)}")

    progress.empty()
    status.empty()

    df = pd.DataFrame(results)
    valid_scores = df["匹配分数"].dropna()
    if not valid_scores.empty:
        df = df.sort_values(by="匹配分数", ascending=False, na_position="last")

    st.subheader("分析结果")
    col1, col2, col3 = st.columns(3)
    col1.metric("文件数量", len(df))
    col2.metric("平均分", f"{valid_scores.mean():.1f}" if not valid_scores.empty else "-")
    col3.metric("最高分", f"{int(valid_scores.max())}" if not valid_scores.empty else "-")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "匹配分数": st.column_config.ProgressColumn(
                "匹配分数",
                min_value=0,
                max_value=100,
                format="%d 分",
            ),
            "核心优势": st.column_config.TextColumn("核心优势", width="medium"),
            "主要劣势": st.column_config.TextColumn("主要劣势", width="medium"),
            "面试建议": st.column_config.TextColumn("面试建议", width="medium"),
        },
    )

    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="下载 CSV 结果",
        data=csv,
        file_name="analysis_results.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()