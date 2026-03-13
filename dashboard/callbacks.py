from dash import Input, Output
import pandas as pd
import plotly.express as px


def register_callbacks(app):
    @app.callback(
        Output("sales_trend_chart", "figure"),
        Input("eda-dataset-store", "data"),
    )
    def update_sales_trend_chart(dataset):
        df = pd.DataFrame(dataset)
        df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
        sales_trend = (
            df.dropna(subset=["order_purchase_timestamp"])
            .assign(order_month=lambda frame: frame["order_purchase_timestamp"].dt.to_period("M").astype(str))
            .groupby("order_month", as_index=False)["total_order_value"]
            .sum()
            .rename(columns={"total_order_value": "revenue"})
        )
        fig = px.line(sales_trend, x="order_month", y="revenue", markers=True, title="Monthly Revenue Trend")
        fig.update_layout(template="plotly_white", xaxis_title="Month", yaxis_title="Revenue")
        return fig

    @app.callback(
        Output("review_score_distribution", "figure"),
        Input("eda-dataset-store", "data"),
    )
    def update_review_score_distribution(dataset):
        df = pd.DataFrame(dataset)
        review_counts = (
            pd.to_numeric(df["review_score"], errors="coerce")
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        review_counts.columns = ["review_score", "count"]
        fig = px.bar(review_counts, x="review_score", y="count", title="Review Score Distribution")
        fig.update_layout(template="plotly_white", xaxis_title="Review Score", yaxis_title="Count")
        return fig

    @app.callback(
        Output("delivery_vs_review", "figure"),
        Input("eda-dataset-store", "data"),
    )
    def update_delivery_vs_review(dataset):
        df = pd.DataFrame(dataset)
        df["review_score"] = pd.to_numeric(df["review_score"], errors="coerce")
        df["delivery_time"] = pd.to_numeric(df["delivery_time"], errors="coerce")
        plot_df = df.dropna(subset=["review_score", "delivery_time"])
        fig = px.box(
            plot_df,
            x="review_score",
            y="delivery_time",
            title="Delivery Time vs Review Score",
        )
        fig.update_layout(template="plotly_white", xaxis_title="Review Score", yaxis_title="Delivery Time")
        return fig

    @app.callback(
        Output("top_categories_chart", "figure"),
        Input("eda-dataset-store", "data"),
    )
    def update_top_categories_chart(dataset):
        df = pd.DataFrame(dataset)
        category_summary = (
            df.groupby("most_common_product_category", as_index=False)["total_order_value"]
            .sum()
            .rename(columns={"total_order_value": "revenue"})
            .sort_values("revenue", ascending=False)
            .head(10)
        )
        fig = px.bar(
            category_summary.sort_values("revenue"),
            x="revenue",
            y="most_common_product_category",
            orientation="h",
            title="Top Product Categories by Revenue",
        )
        fig.update_layout(template="plotly_white", xaxis_title="Revenue", yaxis_title="Product Category")
        return fig

    @app.callback(
        Output("customer_order_frequency", "figure"),
        Input("eda-dataset-store", "data"),
    )
    def update_customer_order_frequency(dataset):
        df = pd.DataFrame(dataset)
        customer_orders = (
            df.groupby("customer_id", as_index=False)["order_id"]
            .count()
            .rename(columns={"order_id": "order_count"})
        )
        fig = px.histogram(
            customer_orders,
            x="order_count",
            nbins=20,
            title="Customer Order Frequency",
        )
        fig.update_layout(template="plotly_white", xaxis_title="Order Count", yaxis_title="Customers")
        return fig

    @app.callback(
        Output("feature_importance_chart", "figure"),
        Input("feature-importance-store", "data"),
    )
    def update_feature_importance_chart(dataset):
        df = pd.DataFrame(dataset)
        top_features = df.sort_values("importance", ascending=False).head(15).sort_values("importance")
        fig = px.bar(
            top_features,
            x="importance",
            y="feature",
            orientation="h",
            title="Top LightGBM Features",
        )
        fig.update_layout(template="plotly_white", xaxis_title="Importance", yaxis_title="Feature")
        return fig

    @app.callback(
        Output("model_comparison_chart", "figure"),
        Input("model-comparison-store", "data"),
    )
    def update_model_comparison_chart(dataset):
        df = pd.DataFrame(dataset)
        metric_columns = [column for column in ["accuracy", "precision", "recall", "f1_score"] if column in df.columns]
        plot_df = df.melt(id_vars="model", value_vars=metric_columns, var_name="metric", value_name="score")
        fig = px.bar(
            plot_df,
            x="model",
            y="score",
            color="metric",
            barmode="group",
            title="Model Comparison Metrics",
        )
        fig.update_layout(template="plotly_white", xaxis_title="Model", yaxis_title="Score")
        return fig
