#!/usr/bin/env python3
"""
Skill 5.2: 文本反馈分析

自动分析用户文本反馈，进行情感分析和主题分类
"""

import pandas as pd
import numpy as np
import json
import os
import re
from datetime import datetime, timedelta

# ============================================================
# 1. 数据生成
# ============================================================

def generate_sample_data(n_users: int = 2000, output_path: str = "sample_feedback_data.csv"):
    """
    生成用户反馈数据
    """
    np.random.seed(42)
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 6, 1)

    # 预设反馈模板
    feedback_templates = {
        'positive': {
            'AI准确性': [
                "Great product! Really helps me with my daily work.",
                "Excellent tool for coding and analysis.",
                "The best AI assistant I've ever used.",
                "Fast, accurate, and reliable.",
                "Code interpreter works flawlessly.",
            ],
            '性能速度': [
                "Very intuitive interface, easy to use.",
                "Amazing how quickly it generates content.",
                "Perfect for data analysis tasks.",
                "The Canvas feature is a game changer.",
                "Love the new features, keep up the good work!"
            ],
            '功能特性': [
                "The file upload feature is incredibly useful.",
                "Great for brainstorming and writing.",
                "Life-changing for my productivity.",
                "Highly recommend to colleagues.",
                "Love the AI capabilities, very accurate and fast."
            ],
            '界面/体验': [
                "Very intuitive interface, easy to use.",
                "The Canvas feature is a game changer.",
                "Great product! Really helps me with my daily work."
            ],
            '价格/付费': [
                "Worth every penny.",
                "Great value for the price.",
                "Best investment for my work."
            ],
        },
        'negative': {
            'AI准确性': [
                "Sometimes the responses are inaccurate.",
                "Disappointed with the accuracy.",
                "I can't trust the output completely.",
                "The AI often misunderstands my queries."
            ],
            '性能速度': [
                "The app crashes too often on my phone.",
                "Response time is too slow sometimes.",
                "Too slow for my workflow.",
                "The mobile app needs improvement."
            ],
            '价格/付费': [
                "Too expensive for what it offers.",
                "The price increase is not justified.",
                "Free tier is too limited.",
                "Not worth the money."
            ],
            '界面/体验': [
                "The interface is confusing and cluttered.",
                "I don't like the new UI design.",
                "Need more customization options.",
                "The layout is hard to navigate."
            ],
            '功能特性': [
                "Too many bugs in the latest update.",
                "Missing some important features.",
                "I can't use it offline.",
                "Features are limited."
            ]
        },
        'neutral': {
            '性能速度': [
                "It's okay, does the job.",
                "Works fine for my needs.",
                "Good but not great."
            ],
            '功能特性': [
                "Pretty standard AI tool.",
                "Has some useful features.",
                "Trying it out to see if it's worth it."
            ],
            'AI准确性': [
                "Decent tool for basic tasks.",
                "Average performance overall.",
                "Could be better with more features."
            ],
            '其他': [
                "Not sure if I'll continue using it.",
                "Looking for alternatives."
            ]
        }
    }

    users = []
    sentiments = ['positive', 'negative', 'neutral']
    sentiment_weights = [0.55, 0.25, 0.20]

    for i in range(n_users):
        user_id = f"user_{i:05d}"
        feedback_date = start_date + timedelta(days=np.random.randint(0, 150))
        if feedback_date > end_date:
            feedback_date = end_date

        sentiment = np.random.choice(sentiments, p=sentiment_weights)
        topic = np.random.choice(list(feedback_templates[sentiment].keys()))
        feedback = np.random.choice(feedback_templates[sentiment][topic])

        if sentiment == 'positive':
            nps_score = np.random.choice([9, 10], p=[0.6, 0.4])
        elif sentiment == 'negative':
            nps_score = np.random.choice([0, 1, 2, 3, 4, 5, 6], p=[0.1, 0.1, 0.15, 0.15, 0.2, 0.15, 0.15])
        else:
            nps_score = np.random.choice([7, 8], p=[0.5, 0.5])

        users.append({
            'user_id': user_id,
            'feedback_date': feedback_date.strftime('%Y-%m-%d'),
            'feedback_text': feedback,
            'sentiment': sentiment,
            'topic': topic,
            'nps_score': nps_score,
            'feedback_length': len(feedback)
        })

    df = pd.DataFrame(users)
    df.to_csv(output_path, index=False)
    print(f"✅ Sample data saved to: {output_path}")
    print(f"   Total feedback: {len(df)}")
    print(f"   Positive: {df[df['sentiment']=='positive'].shape[0]}")
    print(f"   Negative: {df[df['sentiment']=='negative'].shape[0]}")
    print(f"   Neutral: {df[df['sentiment']=='neutral'].shape[0]}")
    return df


def load_data(file_path: str = "sample_feedback_data.csv"):
    """加载数据，如果文件不存在则生成"""
    if not os.path.exists(file_path):
        print("📊 Generating sample data...")
        generate_sample_data()
    return pd.read_csv(file_path)


# ============================================================
# 2. 主题分类（基于关键词匹配）
# ============================================================

TOPIC_KEYWORDS = {
    'AI准确性': ['accurate', 'accuracy', 'incorrect', 'wrong', 'error', 'hallucin', 'trust', 'reliable'],
    '性能速度': ['fast', 'slow', 'speed', 'response time', 'lag', 'quick', 'crash', 'freeze'],
    '价格/付费': ['price', 'expensive', 'cost', 'free', 'paid', 'money', 'worth', 'value'],
    '界面/体验': ['interface', 'cluttered', 'confusing', 'intuitive', 'design', 'ui', 'layout', 'navigate'],
    '功能特性': ['feature', 'tool', 'code', 'analysis', 'canvas', 'upload', 'offline', 'integration'],
    '客户支持': ['support', 'help', 'customer service', 'respond', 'reply'],
    '稳定性': ['crash', 'bug', 'freeze', 'stable', 'reliable', 'glitch'],
}

SENTIMENT_KEYWORDS = {
    'positive': ['great', 'love', 'excellent', 'amazing', 'best', 'perfect', 'helpful', 'recommend', 'flawlessly', 'game changer', 'worth', 'value', 'impressive', 'awesome', 'fantastic', 'brilliant', 'superb', 'outstanding'],
    'negative': ['bad', 'terrible', 'horrible', 'disappointed', 'frustrating', 'annoying', 'confusing', 'crash', 'bug', 'slow', 'expensive', 'limited', 'missing', 'fail', 'useless', 'awful', 'waste']
}


def classify_topic(text):
    """基于关键词匹配进行主题分类"""
    text_lower = text.lower()
    matched_topics = []
    for topic, keywords in TOPIC_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                matched_topics.append(topic)
                break
    if not matched_topics:
        return '其他'
    return ', '.join(matched_topics[:2])


def classify_sentiment(text):
    """基于关键词进行情感分类"""
    text_lower = text.lower()
    pos_count = sum(1 for w in SENTIMENT_KEYWORDS['positive'] if w in text_lower)
    neg_count = sum(1 for w in SENTIMENT_KEYWORDS['negative'] if w in text_lower)
    if pos_count > neg_count:
        return 'positive'
    elif neg_count > pos_count:
        return 'negative'
    else:
        return 'neutral'


def extract_keywords(text):
    """提取关键词"""
    stopwords = {'the', 'and', 'for', 'with', 'that', 'this', 'from', 'have', 'are', 'was', 'were', 'but', 'not', 'all', 'can', 'has', 'its', 'our', 'will', 'about', 'after', 'because', 'even', 'into', 'like', 'more', 'than', 'then', 'when', 'where', 'which', 'while', 'without'}
    words = re.findall(r'\b[a-z]+\b', text.lower())
    keywords = [w for w in words if w not in stopwords and len(w) > 3]
    return keywords


# ============================================================
# 3. 分析函数
# ============================================================

def analyze_feedback(df):
    """完整的反馈分析"""

    df['topic'] = df['feedback_text'].apply(classify_topic)
    df['sentiment_auto'] = df['feedback_text'].apply(classify_sentiment)
    df['keywords'] = df['feedback_text'].apply(extract_keywords)

    # 情感统计
    sentiment_counts = df['sentiment_auto'].value_counts().to_dict()
    sentiment_pct = {k: v/len(df)*100 for k, v in sentiment_counts.items()}

    # 主题统计
    topic_counts = df['topic'].value_counts().to_dict()
    topic_pct = {k: v/len(df)*100 for k, v in topic_counts.items()}

    # NPS vs 情感
    nps_by_sentiment = df.groupby('sentiment_auto')['nps_score'].mean().to_dict()

    # 高频关键词
    all_keywords = []
    for keywords in df['keywords']:
        all_keywords.extend(keywords)
    keyword_counts = pd.Series(all_keywords).value_counts().head(15).to_dict()

    # ===== 情感 × 主题 × 关键词 交叉分析 =====
    cross_results = []
    for sentiment in ['positive', 'negative', 'neutral']:
        for topic in df['topic'].unique():
            subset = df[(df['sentiment_auto'] == sentiment) & (df['topic'] == topic)]
            if len(subset) == 0:
                continue
            # 提取该组合下的高频关键词
            all_kw = []
            for kw in subset['keywords']:
                all_kw.extend(kw)
            top_kw = pd.Series(all_kw).value_counts().head(3).to_dict()
            cross_results.append({
                'sentiment': sentiment,
                'topic': topic,
                'count': len(subset),
                'pct': len(subset) / len(df) * 100,
                'top_keywords': top_kw,
                'examples': subset['feedback_text'].head(3).tolist()
            })

    cross_df = pd.DataFrame(cross_results)

    return {
        'sentiment_counts': sentiment_counts,
        'sentiment_pct': sentiment_pct,
        'topic_counts': topic_counts,
        'topic_pct': topic_pct,
        'nps_by_sentiment': nps_by_sentiment,
        'keyword_counts': keyword_counts,
        'cross_df': cross_df,
        'total': len(df),
        'df': df
    }


# ============================================================
# 4. HTML 报告生成
# ============================================================

def generate_html_report(results, output_path="output/feedback_report.html"):
    """生成反馈分析报告"""

    total = results['total']
    cross_df = results['cross_df']

    # ===== 概览卡片 =====
    overview_cards = f"""
    <div class="stat-grid">
        <div class="stat-card"><div class="label">总反馈</div><div class="value">{total:,}</div></div>
        <div class="stat-card"><div class="label">正面</div><div class="value">{results['sentiment_counts'].get('positive', 0):,}</div></div>
        <div class="stat-card"><div class="label">负面</div><div class="value">{results['sentiment_counts'].get('negative', 0):,}</div></div>
        <div class="stat-card"><div class="label">中性</div><div class="value">{results['sentiment_counts'].get('neutral', 0):,}</div></div>
        <div class="stat-card"><div class="label">正面占比</div><div class="value">{results['sentiment_pct'].get('positive', 0):.1f}%</div></div>
        <div class="stat-card"><div class="label">负面占比</div><div class="value">{results['sentiment_pct'].get('negative', 0):.1f}%</div></div>
    </div>
    """

    # ===== 指标说明 =====
    metrics_definition = """
    <div class="metrics-definition">
        <div class="def-item">
            <span class="def-name">📐 情感 (Sentiment)</span>
            <span class="def-desc">基于关键词判断的反馈倾向：<strong>正面</strong>（满意/推荐/赞扬）、<strong>负面</strong>（不满/抱怨/批评）、<strong>中性</strong>（客观描述/无明确倾向）</span>
        </div>
        <div class="def-item">
            <span class="def-name">📐 主题 (Topic)</span>
            <span class="def-desc">基于关键词匹配的反馈话题：AI准确性、性能速度、价格/付费、界面/体验、功能特性、客户支持、稳定性</span>
        </div>
        <div class="def-item">
            <span class="def-name">📐 关键词 (Keyword)</span>
            <span class="def-desc">从反馈中提取的核心词汇（过滤停用词和短词），反映用户关注的具体方面</span>
        </div>
        <div class="def-item">
            <span class="def-name">📐 情感×主题交叉</span>
            <span class="def-desc">同一主题下不同情感倾向的分布，帮助定位具体问题（例如：性能速度主题下，正面反馈关注"快速"，负面反馈关注"卡顿"）</span>
        </div>
    </div>
    """

    # ===== 情感统计 =====
    sentiment_rows = ""
    sentiment_labels = {'positive': '正面', 'negative': '负面', 'neutral': '中性'}
    sentiment_colors = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#f39c12'}
    for sentiment, count in results['sentiment_counts'].items():
        pct = results['sentiment_pct'].get(sentiment, 0)
        avg_nps = results['nps_by_sentiment'].get(sentiment, 0)
        sentiment_rows += f"""
        <tr>
            <td><span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:{sentiment_colors.get(sentiment, '#888')};"></span> {sentiment_labels.get(sentiment, sentiment)}</td>
            <td>{count:,}</td>
            <td>{pct:.1f}%</td>
            <td>{avg_nps:.2f}</td>
        </tr>
        """

    # ===== 主题统计 =====
    topic_rows = ""
    for topic, count in sorted(results['topic_counts'].items(), key=lambda x: x[1], reverse=True)[:10]:
        pct = count / total * 100
        topic_rows += f"""
        <tr>
            <td><strong>{topic}</strong></td>
            <td>{count:,}</td>
            <td>{pct:.1f}%</td>
        </tr>
        """

    # ===== 高频关键词 =====
    keyword_rows = ""
    for keyword, count in list(results['keyword_counts'].items())[:15]:
        keyword_rows += f"""
        <tr>
            <td><code>{keyword}</code></td>
            <td>{count}</td>
        </tr>
        """

    # ===== 情感×主题交叉分析 =====
    cross_rows = ""
    sentiment_labels_short = {'positive': '👍 正面', 'negative': '👎 负面', 'neutral': '➖ 中性'}
    for _, row in cross_df.iterrows():
        keywords_str = ', '.join([f"{k}({v})" for k, v in row['top_keywords'].items()])
        example = row['examples'][0] if row['examples'] else ''
        # 截断过长的示例
        if len(example) > 80:
            example = example[:80] + "..."
        cross_rows += f"""
        <tr>
            <td>{sentiment_labels_short.get(row['sentiment'], row['sentiment'])}</td>
            <td><strong>{row['topic']}</strong></td>
            <td>{row['count']:,}</td>
            <td>{row['pct']:.1f}%</td>
            <td style="font-size:0.85rem;">{keywords_str}</td>
            <td style="font-size:0.85rem;font-style:italic;color:#555;">"{example}"</td>
        </tr>
        """

    # ===== 反馈示例 =====
    example_rows = ""
    for sentiment in ['positive', 'negative', 'neutral']:
        df_subset = results['df'][results['df']['sentiment_auto'] == sentiment]
        samples = df_subset.head(3)
        label = {'positive': '正面', 'negative': '负面', 'neutral': '中性'}.get(sentiment, sentiment)
        example_rows += f"""
        <div class="example-group">
            <h4>{label}</h4>
        """
        for _, row in samples.iterrows():
            example_rows += f"""
            <div class="example-item">
                <span class="example-text">"{row['feedback_text']}"</span>
                <span class="example-topic">主题: {row['topic']} | 情感: {sentiment}</span>
            </div>
            """
        example_rows += "</div>"

    html = f'''<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>文本反馈分析 | Skill 5.2</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        *{{margin:0;padding:0;box-sizing:border-box}}
        body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#f0f2f5;padding:40px 20px}}
        .container{{max-width:1400px;margin:0 auto}}

        .header{{background:white;border-radius:20px;padding:30px;margin-bottom:30px;text-align:center;box-shadow:0 2px 10px rgba(0,0,0,0.08)}}
        .header h1{{color:#1a1a2e;font-size:2rem}}
        .header .subtitle{{color:#666;margin-top:8px}}

        .section{{background:white;border-radius:20px;padding:25px;margin-bottom:30px;box-shadow:0 2px 10px rgba(0,0,0,0.08)}}
        .section h2{{color:#1a1a2e;font-size:1.2rem;margin-bottom:20px;padding-bottom:10px;border-bottom:2px solid #667eea}}

        .stat-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px}}
        .stat-card{{background:#f8f9fa;padding:20px;border-radius:16px;text-align:center;border-top:4px solid #667eea}}
        .stat-card .label{{font-size:0.8rem;color:#888}}
        .stat-card .value{{font-size:1.5rem;font-weight:bold;color:#1a1a2e}}

        .metrics-definition{{
            display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin-top:10px;
        }}
        .def-item{{
            background:#f8f9fa;padding:12px 16px;border-radius:10px;border-left:3px solid #667eea;
        }}
        .def-item .def-name{{font-weight:600;color:#1a1a2e;display:block;margin-bottom:4px}}
        .def-item .def-desc{{font-size:0.85rem;color:#555;line-height:1.5}}

        .table-wrapper{{overflow-x:auto}}
        table{{width:100%;border-collapse:collapse;font-size:0.9rem}}
        th,td{{padding:10px 14px;text-align:center;border-bottom:1px solid #eee}}
        th{{background:#f8f9fa;font-weight:600;color:#667eea}}
        tr:hover td{{background:#fafafa}}
        code{{background:#e8eaed;padding:2px 8px;border-radius:4px;font-size:0.85rem}}

        .example-group{{margin-bottom:16px}}
        .example-group h4{{color:#1a1a2e;margin-bottom:8px}}
        .example-item{{
            background:#f8f9fa;padding:10px 14px;border-radius:8px;margin-bottom:4px;
            display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;
        }}
        .example-text{{font-style:italic;color:#333;font-size:0.9rem}}
        .example-topic{{font-size:0.75rem;color:#888}}

        .chart-container{{max-width:500px;margin:20px auto}}
        .cross-table td{{vertical-align:middle}}

        .footer{{text-align:center;padding:20px;color:#aaa;font-size:0.8rem}}

        @media(max-width:768px){{.stat-grid,.metrics-definition{{grid-template-columns:repeat(2,1fr)}}}}
    </style>
</head>
<body>
<div class="container">

    <div class="header">
        <h1>💬 文本反馈分析</h1>
        <div class="subtitle">用户反馈情感分析 · 主题分类 · 关键词提取 · 交叉下钻</div>
    </div>

    <!-- ====== 指标说明 ====== -->
    <div class="section">
        <h2>📐 指标说明</h2>
        {metrics_definition}
    </div>

    <!-- ====== 概览 ====== -->
    <div class="section">
        <h2>📊 概览</h2>
        {overview_cards}
    </div>

    <!-- ====== 情感分析 ====== -->
    <div class="section">
        <h2>📈 情感分析</h2>
        <div class="table-wrapper">
            <table>
                <thead><tr><th>情感</th><th>数量</th><th>占比</th><th>平均 NPS</th></tr></thead>
                <tbody>{sentiment_rows}</tbody>
            </table>
        </div>
        <div class="chart-container">
            <canvas id="sentimentChart"></canvas>
        </div>
    </div>

    <!-- ====== 主题分类 ====== -->
    <div class="section">
        <h2>📋 主题分类 (Top 10)</h2>
        <div class="table-wrapper">
            <table>
                <thead><tr><th>主题</th><th>提及次数</th><th>占比</th></tr></thead>
                <tbody>{topic_rows}</tbody>
            </table>
        </div>
    </div>

    <!-- ====== 高频关键词 ====== -->
    <div class="section">
        <h2>🔑 高频关键词</h2>
        <div class="table-wrapper">
            <table>
                <thead><tr><th>关键词</th><th>出现次数</th></tr></thead>
                <tbody>{keyword_rows}</tbody>
            </table>
        </div>
    </div>

    <!-- ====== 情感 × 主题 交叉分析 ====== -->
    <div class="section">
        <h2>📊 情感 × 主题 交叉分析</h2>
        <p style="color:#888;font-size:0.9rem;margin-bottom:12px;">
            同一主题下不同情感倾向的分布 + 高频关键词 + 示例反馈
        </p>
        <div class="table-wrapper">
            <table class="cross-table">
                <thead><tr><th>情感</th><th>主题</th><th>数量</th><th>占比</th><th>Top 关键词</th><th>示例反馈</th></tr></thead>
                <tbody>{cross_rows}</tbody>
            </table>
        </div>
    </div>

    <!-- ====== 反馈示例 ====== -->
    <div class="section">
        <h2>📝 反馈示例</h2>
        {example_rows}
    </div>

    <div class="footer">
        <p>Generated by Skill 5.2: 文本反馈分析</p>
    </div>
</div>

<script>
    const sentimentCtx = document.getElementById('sentimentChart').getContext('2d');
    new Chart(sentimentCtx, {{
        type: 'pie',
        data: {{
            labels: ['正面', '负面', '中性'],
            datasets: [{{
                data: [
                    {results['sentiment_counts'].get('positive', 0)},
                    {results['sentiment_counts'].get('negative', 0)},
                    {results['sentiment_counts'].get('neutral', 0)}
                ],
                backgroundColor: ['#2ecc71', '#e74c3c', '#f39c12']
            }}]
        }},
        options: {{
            responsive: true,
            plugins: {{
                legend: {{ position: 'bottom' }},
                tooltip: {{
                    callbacks: {{
                        label: function(context) {{
                            let total = context.dataset.data.reduce((a,b) => a + b, 0);
                            return context.label + ': ' + context.raw + ' (' + (context.raw/total*100).toFixed(1) + '%)';
                        }}
                    }}
                }}
            }}
        }}
    }});
</script>
</body>
</html>'''

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"✅ Report saved: {output_path}")
    return output_path


# ============================================================
# 5. 主函数
# ============================================================

def main():
    print("=" * 60)
    print("Skill 5.2: 文本反馈分析")
    print("=" * 60)

    df = load_data()
    print(f"Loaded {len(df)} feedback items")

    print("\n📊 Analyzing feedback...")
    results = analyze_feedback(df)

    print("\n" + "-" * 50)
    print("FEEDBACK ANALYSIS RESULTS")
    print("-" * 50)
    print(f"  Total: {results['total']}")
    print(f"  Positive: {results['sentiment_counts'].get('positive', 0)} ({results['sentiment_pct'].get('positive', 0):.1f}%)")
    print(f"  Negative: {results['sentiment_counts'].get('negative', 0)} ({results['sentiment_pct'].get('negative', 0):.1f}%)")
    print(f"  Neutral: {results['sentiment_counts'].get('neutral', 0)} ({results['sentiment_pct'].get('neutral', 0):.1f}%)")

    print("\n  Cross analysis (sentiment × topic):")
    for _, row in results['cross_df'].iterrows():
        print(f"    {row['sentiment']} + {row['topic']}: {row['count']} ({row['pct']:.1f}%)")

    print("\n📄 Generating HTML report...")
    report_path = generate_html_report(results)

    print("\n" + "=" * 60)
    print("✅ DONE!")
    print("=" * 60)
    print(f"\n📁 Open report: {report_path}")


if __name__ == "__main__":
    main()
