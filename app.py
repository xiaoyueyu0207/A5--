from __future__ import annotations

import traceback

import numpy as np
import pandas as pd
import streamlit as st

from vision_lab import (
    CIFAR_CLASSES,
    DIGIT_CLASSES,
    compare_pretrained_resnets,
    generate_backprop_dataset,
    init_backprop_model,
    plot_cifar_prediction_grid,
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_digit_prediction_grid,
    plot_histogram,
    plot_lenet_history,
    plot_loss_curve,
    plot_resnet_comparison,
    plot_resnet_history,
    run_hog_bow_svm_experiment,
    single_sample_backprop_details,
    train_backprop_epochs,
    train_lenet_digits,
    backprop_accuracy,
    backprop_forward,
    backprop_loss,
)


st.set_page_config(
    page_title="A5 图像分类与神经网络实验平台",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


PAGE_OPTIONS = {
    "overview": "实验总览",
    "hog": "HOG + BoW + SVM",
    "backprop": "反向传播演示",
    "cnn": "CNN 训练与测试",
    "resnet": "预训练 ResNet 对比",
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Noto+Sans+SC:wght@400;500;700;800&display=swap');

        :root {
            --paper: rgba(248, 251, 255, 0.88);
            --line: rgba(34, 82, 140, 0.12);
            --text: #102542;
            --muted: #58708e;
            --accent: #165ba8;
            --accent-soft: rgba(22, 91, 168, 0.09);
            --shadow: 0 20px 56px rgba(34, 82, 140, 0.09);
        }

        html, body, [class*="css"] {
            font-family: "Noto Sans SC", "Space Grotesk", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 14%, rgba(86, 154, 255, 0.18), transparent 22%),
                radial-gradient(circle at 82% 10%, rgba(141, 198, 255, 0.14), transparent 24%),
                linear-gradient(180deg, #f7fbff 0%, #eef4fb 48%, #e8f0fa 100%);
            color: var(--text);
        }

        [data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
            display: none !important;
        }

        .block-container {
            max-width: 1420px;
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }

        .hero-card, .panel-card, .tip-card {
            background: var(--paper);
            border: 1px solid rgba(255,255,255,0.76);
            box-shadow: var(--shadow);
            border-radius: 24px;
            backdrop-filter: blur(12px);
        }

        .hero-card {
            padding: 1.55rem 1.7rem;
            margin-bottom: 1rem;
        }

        .panel-card, .tip-card {
            padding: 1.05rem 1.2rem;
            margin-bottom: 1rem;
        }

        .hero-topline, .panel-topline {
            display: inline-flex;
            align-items: center;
            padding: 0.38rem 0.76rem;
            border-radius: 999px;
            font-size: 0.78rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid var(--line);
        }

        .hero-title {
            margin: 0.7rem 0 0.5rem 0;
            font-family: "Space Grotesk", "Noto Sans SC", sans-serif;
            font-size: 2.45rem;
            line-height: 1.02;
            letter-spacing: -0.04em;
            font-weight: 700;
        }

        .hero-subtitle, .panel-desc, .tip-copy {
            color: var(--muted);
            line-height: 1.8;
        }

        .hero-subtitle {
            margin: 0;
            max-width: 980px;
        }

        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.7rem;
            margin-top: 1rem;
        }

        .chip {
            padding: 0.42rem 0.8rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.78);
            border: 1px solid var(--line);
            color: #15467e;
            font-size: 0.84rem;
        }

        [data-testid="stSidebar"] {
            background: rgba(244, 249, 255, 0.94);
            border-right: 1px solid rgba(34, 82, 140, 0.08);
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
            border-radius: 16px;
            padding: 0.64rem 0.7rem;
            margin-bottom: 0.42rem;
            border: 1px solid rgba(34, 82, 140, 0.08);
            background: rgba(255,255,255,0.82);
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
            background: linear-gradient(135deg, #15467e, #2c7be5);
            color: white;
            border-color: transparent;
            box-shadow: 0 14px 28px rgba(44, 123, 229, 0.18);
        }

        [data-testid="stMetric"], [data-testid="stFileUploaderDropzone"], .stAlert, div[data-testid="stCodeBlock"] {
            border-radius: 18px;
            border: 1px solid var(--line);
            background: rgba(255,255,255,0.84);
            box-shadow: 0 10px 24px rgba(34, 82, 140, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-topline">Image Processing Lab A5</div>
            <div class="hero-title">图像分类与神经网络交互实验平台</div>
            <p class="hero-subtitle">
                把传统视觉特征、手写反向传播、卷积神经网络训练，以及不同深度预训练 ResNet 的迁移学习对比，
                统一做成一个可交互的 Streamlit 前端。侧边栏就是实验导航，每个模块都能直接运行、查看结果和图表。
            </p>
            <div class="chip-row">
                <div class="chip">HOG + Bag of Words + SVM</div>
                <div class="chip">Manual Backpropagation</div>
                <div class="chip">LeNet-5 on Digits</div>
                <div class="chip">Pretrained ResNet Transfer Learning</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_intro(title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-topline">Interactive Module</div>
            <h3 style="margin:0.65rem 0 0.4rem 0;">{title}</h3>
            <p class="panel-desc" style="margin:0;">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_exception(exc: Exception) -> None:
    st.error(str(exc))
    with st.expander("查看详细报错"):
        st.code("".join(traceback.format_exception(exc)))


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## A5 实验导航")
        st.caption("标签页直接放在侧边栏，点击即可切换模块。")
        selected = st.radio(
            "实验页面",
            options=list(PAGE_OPTIONS.keys()),
            format_func=lambda key: PAGE_OPTIONS[key],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown(
            """
            **说明**

            - HOG / 反向传播 / LeNet 使用本地内置数据集
            - ResNet 对比复用本机 CIFAR-10 数据
            - 预训练权重首次加载时可能需要联网下载
            """
        )
        return selected


def render_overview_page() -> None:
    render_page_intro(
        "实验目标概览",
        "本页面对应课程作业中的四个要求，并在一个统一界面里给出原理说明、交互控件、训练结果和可视化。",
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            """
            <div class="tip-card">
                <h4 style="margin-top:0;">1. HOG + BoW + SVM</h4>
                <p class="tip-copy">
                    使用 HOG 风格局部描述子构造视觉词袋，再把图像编码成直方图特征，
                    最后交给 SVM 做分类，展示传统机器学习图像识别流程。
                </p>
            </div>
            <div class="tip-card">
                <h4 style="margin-top:0;">2. 反向传播演示</h4>
                <p class="tip-copy">
                    用 Numpy 手写一个两层神经网络，在二维月牙数据上显示前向传播、损失、梯度和参数更新。
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="tip-card">
                <h4 style="margin-top:0;">3. CNN 训练与测试</h4>
                <p class="tip-copy">
                    实现 LeNet-5 风格卷积网络，对手写数字数据集进行训练和测试，并显示曲线、混淆矩阵和预测样例。
                </p>
            </div>
            <div class="tip-card">
                <h4 style="margin-top:0;">4. 预训练 ResNet 对比</h4>
                <p class="tip-copy">
                    对比不同深度的 ResNet18 / ResNet34 / ResNet50 在 CIFAR-10 子集上的迁移学习表现，
                    查看精度、耗时和参数规模之间的差异。
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info("建议先从侧边栏进入“反向传播演示”看神经网络训练机制，再切到 CNN 和 ResNet 页面观察更复杂模型的效果。")


def render_hog_page() -> None:
    render_page_intro(
        "HOG + Bag of Words + SVM 图像分类",
        "以 sklearn 手写数字数据集为例，将每张图像拆成多个局部 HOG 描述子，聚类成视觉词典，再用词频直方图训练 SVM。",
    )

    with st.form("hog_form"):
        c1, c2, c3, c4 = st.columns(4)
        vocab_size = c1.slider("视觉词典大小", 16, 96, 48, 8)
        c_value = c2.number_input("SVM C", min_value=0.1, max_value=20.0, value=10.0, step=0.1)
        sample_limit = c3.slider("参与实验的样本数", 300, 1797, 1200, 100)
        test_ratio = c4.slider("测试集比例", 0.1, 0.4, 0.25, 0.05)
        submitted = st.form_submit_button("运行 HOG + BoW + SVM")

    if submitted:
        with st.spinner("正在提取 HOG 描述子、构建视觉词袋并训练 SVM..."):
            st.session_state.hog_report = run_hog_bow_svm_experiment(
                vocab_size=vocab_size,
                c_value=float(c_value),
                test_ratio=float(test_ratio),
                sample_limit=int(sample_limit),
            )

    report = st.session_state.get("hog_report")
    if not report:
        st.info("调整参数后点击“运行 HOG + BoW + SVM”即可开始实验。")
        return

    metric_cols = st.columns(4)
    metric_cols[0].metric("测试准确率", f"{report['accuracy']:.4f}")
    metric_cols[1].metric("词典大小", str(report["vocab_size"]))
    metric_cols[2].metric("每图描述子数", str(report["descriptors_per_image"]))
    metric_cols[3].metric("单个描述子维度", str(report["descriptor_dim"]))

    sample_index = st.slider("查看测试样本", 0, len(report["y_test"]) - 1, 0)

    left, right = st.columns([1.05, 1.25], gap="large")
    with left:
        st.pyplot(
            plot_confusion_matrix(report["confusion_matrix"], DIGIT_CLASSES, "HOG + BoW + SVM 混淆矩阵"),
            use_container_width=True,
        )
    with right:
        st.image(
            report["x_test"][sample_index],
            caption=(
                f"测试样例 #{sample_index} | 真值: {int(report['y_test'][sample_index])} | "
                f"预测: {int(report['y_pred'][sample_index])}"
            ),
            use_container_width=True,
        )
        st.pyplot(
            plot_histogram(report["bow_test"][sample_index], "该样例的视觉词袋直方图", "Visual Word Index"),
            use_container_width=True,
        )

    with st.expander("查看分类报告"):
        report_table = pd.DataFrame(report["classification_report"]).T
        st.dataframe(report_table, use_container_width=True)

    st.markdown(
        """
        **流程说明**

        1. 先把图像按固定网格划分成多个局部 patch。
        2. 对每个 patch 计算 HOG 风格的方向梯度直方图描述子。
        3. 用 KMeans 聚类这些局部描述子，得到视觉词典。
        4. 用每张图像落入各聚类中心的频次，形成 Bag of Words 直方图。
        5. 用 SVM 对直方图特征进行分类。
        """
    )


def _maybe_reset_backprop_state(
    n_samples: int,
    noise: float,
    hidden_units: int,
    data_seed: int,
) -> None:
    config = {
        "n_samples": n_samples,
        "noise": float(noise),
        "hidden_units": hidden_units,
        "data_seed": data_seed,
    }
    if st.session_state.get("bp_config") != config:
        x, y = generate_backprop_dataset(n_samples=n_samples, noise=noise, random_state=data_seed)
        st.session_state.bp_config = config
        st.session_state.bp_x = x
        st.session_state.bp_y = y
        st.session_state.bp_model = init_backprop_model(hidden_units=hidden_units, seed=7)
        st.session_state.bp_history = []


def render_backprop_page() -> None:
    render_page_intro(
        "神经网络反向传播演示",
        "使用手写两层网络在二维月牙数据集上进行二分类。你可以重置参数、单步训练、多步训练，并查看某个样本的前向与反向传播细节。",
    )

    c1, c2, c3, c4 = st.columns(4)
    n_samples = c1.slider("样本数", 100, 400, 240, 20)
    noise = c2.slider("数据噪声", 0.05, 0.40, 0.18, 0.01)
    hidden_units = c3.slider("隐藏层神经元", 2, 16, 8, 1)
    learning_rate = c4.slider("学习率", 0.01, 1.00, 0.20, 0.01)

    _maybe_reset_backprop_state(n_samples, noise, hidden_units, data_seed=7)

    col_btn1, col_btn2, col_btn3 = st.columns(3)
    if col_btn1.button("重置网络参数", use_container_width=True):
        st.session_state.bp_model = init_backprop_model(hidden_units=hidden_units, seed=int(np.random.randint(0, 10000)))
        st.session_state.bp_history = []
    if col_btn2.button("训练 1 轮", use_container_width=True):
        model, history = train_backprop_epochs(
            st.session_state.bp_model,
            st.session_state.bp_x,
            st.session_state.bp_y,
            learning_rate=learning_rate,
            epochs=1,
            history=st.session_state.bp_history,
        )
        st.session_state.bp_model = model
        st.session_state.bp_history = history
    if col_btn3.button("训练 20 轮", use_container_width=True):
        model, history = train_backprop_epochs(
            st.session_state.bp_model,
            st.session_state.bp_x,
            st.session_state.bp_y,
            learning_rate=learning_rate,
            epochs=20,
            history=st.session_state.bp_history,
        )
        st.session_state.bp_model = model
        st.session_state.bp_history = history

    current_cache = backprop_forward(st.session_state.bp_model, st.session_state.bp_x)
    current_loss = backprop_loss(current_cache["y_hat"], st.session_state.bp_y)
    current_acc = backprop_accuracy(current_cache["y_hat"], st.session_state.bp_y)

    metric_cols = st.columns(4)
    metric_cols[0].metric("当前 Loss", f"{current_loss:.4f}")
    metric_cols[1].metric("当前准确率", f"{current_acc:.4f}")
    metric_cols[2].metric("已训练轮数", str(len(st.session_state.bp_history)))
    metric_cols[3].metric("隐藏层维度", str(hidden_units))

    vis_col, curve_col = st.columns([1.15, 1.0], gap="large")
    with vis_col:
        st.pyplot(
            plot_decision_boundary(st.session_state.bp_model, st.session_state.bp_x, st.session_state.bp_y),
            use_container_width=True,
        )
    with curve_col:
        st.pyplot(plot_loss_curve(st.session_state.bp_history, "Backprop Training Curve"), use_container_width=True)
        st.latex(r"z_1 = XW_1 + b_1,\quad a_1 = \tanh(z_1)")
        st.latex(r"z_2 = a_1W_2 + b_2,\quad \hat{y} = \sigma(z_2)")
        st.latex(r"\frac{\partial L}{\partial W_2} = a_1^T(\hat{y}-y),\quad \frac{\partial L}{\partial W_1} = X^T\delta_1")

    sample_index = st.slider("查看单一样本的传播细节", 0, len(st.session_state.bp_y) - 1, 0)
    details = single_sample_backprop_details(
        st.session_state.bp_model,
        st.session_state.bp_x,
        st.session_state.bp_y,
        sample_index=sample_index,
    )

    detail_col1, detail_col2 = st.columns(2, gap="large")
    with detail_col1:
        st.markdown("**前向传播**")
        st.code(
            "\n".join(
                [
                    f"x = {np.array2string(details['x'], precision=3)}",
                    f"y = {np.array2string(details['y'], precision=3)}",
                    f"z1 = {np.array2string(details['z1'], precision=3)}",
                    f"a1 = {np.array2string(details['a1'], precision=3)}",
                    f"z2 = {np.array2string(details['z2'], precision=3)}",
                    f"y_hat = {np.array2string(details['y_hat'], precision=3)}",
                ]
            ),
            language="text",
        )
    with detail_col2:
        st.markdown("**反向传播梯度**")
        grad_norms = pd.DataFrame(
            {
                "参数": ["W1", "b1", "W2", "b2"],
                "梯度范数": [
                    float(np.linalg.norm(details["grads"]["dW1"])),
                    float(np.linalg.norm(details["grads"]["db1"])),
                    float(np.linalg.norm(details["grads"]["dW2"])),
                    float(np.linalg.norm(details["grads"]["db2"])),
                ],
            }
        )
        st.dataframe(grad_norms, use_container_width=True, hide_index=True)
        st.code(
            "\n".join(
                [
                    f"dW2 = {np.array2string(details['grads']['dW2'], precision=3)}",
                    f"db2 = {np.array2string(details['grads']['db2'], precision=3)}",
                    f"dW1 = {np.array2string(details['grads']['dW1'], precision=3)}",
                    f"db1 = {np.array2string(details['grads']['db1'], precision=3)}",
                ]
            ),
            language="text",
        )


def render_cnn_page() -> None:
    render_page_intro(
        "LeNet-5 风格 CNN 训练与测试",
        "基于手写数字数据集构建 LeNet-5 风格卷积网络。数据会被放大到 32×32，以匹配经典 LeNet 输入尺寸。",
    )

    with st.form("lenet_form"):
        c1, c2, c3, c4 = st.columns(4)
        epochs = c1.slider("训练轮数", 2, 12, 6, 1)
        batch_size = c2.select_slider("Batch Size", options=[16, 32, 64, 96, 128], value=64)
        learning_rate = c3.select_slider("学习率", options=[0.001, 0.003, 0.005, 0.01, 0.02], value=0.01)
        train_size = c4.slider("训练样本数", 600, 1347, 1200, 50)
        submitted = st.form_submit_button("开始训练 LeNet-5")

    if submitted:
        with st.spinner("正在训练 LeNet-5 ..."):
            st.session_state.lenet_report = train_lenet_digits(
                epochs=int(epochs),
                batch_size=int(batch_size),
                learning_rate=float(learning_rate),
                train_size=int(train_size),
            )

    report = st.session_state.get("lenet_report")
    if not report:
        st.info("设置训练参数后点击“开始训练 LeNet-5”即可运行 CNN 实验。")
        return

    metric_cols = st.columns(4)
    metric_cols[0].metric("最终测试准确率", f"{report['final_test_acc']:.4f}")
    metric_cols[1].metric("最终测试损失", f"{report['final_test_loss']:.4f}")
    metric_cols[2].metric("训练耗时", f"{report['elapsed_seconds']:.2f}s")
    metric_cols[3].metric("运行设备", report["device"])

    left, right = st.columns([1.1, 1.0], gap="large")
    with left:
        st.pyplot(plot_lenet_history(report["history"]), use_container_width=True)
    with right:
        st.pyplot(
            plot_confusion_matrix(report["confusion_matrix"], DIGIT_CLASSES, "LeNet-5 测试集混淆矩阵"),
            use_container_width=True,
        )

    st.pyplot(
        plot_digit_prediction_grid(report["test_images"], report["test_labels"], report["sample_preds"]),
        use_container_width=True,
    )

    st.markdown(
        """
        **模型结构**

        `Conv(1→6, 5x5) -> AvgPool -> Conv(6→16, 5x5) -> AvgPool -> FC(120) -> FC(84) -> FC(10)`
        """
    )


def render_resnet_page() -> None:
    render_page_intro(
        "不同深度预训练 ResNet 性能对比",
        "在 CIFAR-10 子集上对 ResNet18 / ResNet34 / ResNet50 做迁移学习对比。为保证交互速度，这里采用冻结主干、只训练分类头的线性探测方式。",
    )

    with st.form("resnet_form"):
        c1, c2, c3 = st.columns([1.4, 0.8, 0.8])
        model_names = c1.multiselect(
            "选择要比较的模型",
            options=["ResNet18", "ResNet34", "ResNet50"],
            default=["ResNet18", "ResNet34", "ResNet50"],
        )
        epochs = c2.slider("训练轮数", 1, 3, 1, 1)
        batch_size = c3.select_slider("Batch Size", options=[8, 16, 32, 48], value=16)
        c4, c5, c6 = st.columns(3)
        train_size = c4.slider("训练样本数", 200, 1200, 600, 100)
        test_size = c5.slider("测试样本数", 100, 500, 300, 50)
        learning_rate = c6.select_slider("学习率", options=[0.0005, 0.001, 0.003, 0.005], value=0.001)
        submitted = st.form_submit_button("开始比较 ResNet")

    if submitted:
        try:
            with st.spinner("正在加载预训练模型并训练分类头，这一步可能稍慢..."):
                st.session_state.resnet_report = compare_pretrained_resnets(
                    model_names=model_names,
                    train_size=int(train_size),
                    test_size=int(test_size),
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    learning_rate=float(learning_rate),
                )
        except Exception as exc:
            show_exception(exc)
            return

    report = st.session_state.get("resnet_report")
    if not report:
        st.info("选择要比较的模型后点击“开始比较 ResNet”，程序会依次训练并生成对比结果。")
        return

    result_rows = pd.DataFrame(
        [
            {
                "模型": item.model_name,
                "参数量(M)": round(item.params_million, 2),
                "可训练参数(M)": round(item.trainable_million, 4),
                "最终测试准确率": round(item.final_acc, 4),
                "最佳测试准确率": round(item.best_acc, 4),
                "训练耗时(s)": round(item.elapsed_seconds, 2),
            }
            for item in report["results"]
        ]
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("比较模型数", str(len(report["results"])))
    metric_cols[1].metric("训练样本数", str(report["train_size"]))
    metric_cols[2].metric("测试样本数", str(report["test_size"]))
    metric_cols[3].metric("运行设备", report["device"])

    st.dataframe(result_rows, use_container_width=True, hide_index=True)

    left, right = st.columns([1.0, 1.0], gap="large")
    with left:
        st.pyplot(plot_resnet_comparison(report["results"]), use_container_width=True)
    with right:
        st.pyplot(plot_resnet_history(report["results"]), use_container_width=True)

    payload = report["sample_payload"]
    if payload:
        sample_col1, sample_col2 = st.columns([1.05, 1.0], gap="large")
        with sample_col1:
            st.pyplot(
                plot_confusion_matrix(payload["confusion_matrix"], CIFAR_CLASSES, "ResNet 测试集混淆矩阵"),
                use_container_width=True,
            )
        with sample_col2:
            st.pyplot(
                plot_cifar_prediction_grid(payload["sample_images"], payload["sample_labels"], payload["sample_preds"]),
                use_container_width=True,
            )

    st.warning("首次进入本页时，如果本机还没有 torchvision 的预训练权重，系统会自动下载对应权重文件。")


def main() -> None:
    inject_styles()
    selected_page = render_sidebar()
    render_hero()

    try:
        if selected_page == "overview":
            render_overview_page()
        elif selected_page == "hog":
            render_hog_page()
        elif selected_page == "backprop":
            render_backprop_page()
        elif selected_page == "cnn":
            render_cnn_page()
        else:
            render_resnet_page()
    except Exception as exc:
        show_exception(exc)


if __name__ == "__main__":
    main()
