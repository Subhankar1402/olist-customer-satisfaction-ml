from pathlib import Path

from dash import dcc, html
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDA_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "eda_ready_dataset.csv"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison_metrics.csv"
LIGHTGBM_IMPORTANCE_PATH = PROJECT_ROOT / "reports" / "lightgbm_feature_importance.csv"


eda_dataset = pd.read_csv(EDA_DATASET_PATH)
model_comparison_metrics = pd.read_csv(MODEL_COMPARISON_PATH)
feature_importance_lightgbm = pd.read_csv(LIGHTGBM_IMPORTANCE_PATH)


def _build_kpi_card(title: str, value: str) -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(title, className="text-muted"),
                html.H3(value, className="mb-0"),
            ]
        ),
        className="shadow-sm h-100",
    )


total_orders = eda_dataset["order_id"].nunique() if "order_id" in eda_dataset.columns else len(eda_dataset)
total_revenue = eda_dataset["total_order_value"].sum() if "total_order_value" in eda_dataset.columns else 0
average_order_value = eda_dataset["total_order_value"].mean() if "total_order_value" in eda_dataset.columns else 0

if "satisfaction_flag" in eda_dataset.columns:
    satisfaction_rate = (eda_dataset["satisfaction_flag"] == 1).mean() * 100
elif "review_score" in eda_dataset.columns:
    satisfaction_rate = (pd.to_numeric(eda_dataset["review_score"], errors="coerce") >= 4).mean() * 100
else:
    satisfaction_rate = 0


empty_figure = go.Figure()
empty_figure.update_layout(template="plotly_white")


layout = dbc.Container(
    [
        dcc.Store(id="eda-dataset-store", data=eda_dataset.to_dict("records")),
        dcc.Store(id="model-comparison-store", data=model_comparison_metrics.to_dict("records")),
        dcc.Store(id="feature-importance-store", data=feature_importance_lightgbm.to_dict("records")),
        html.Div(
            [
                html.H1("E-Commerce Customer Satisfaction Dashboard", className="mb-2"),
                html.P(
                    "Operational, customer, and model insights from the Olist customer satisfaction pipeline.",
                    className="text-muted mb-0",
                ),
            ],
            className="py-4",
        ),
        dbc.Row(
            [
                dbc.Col(_build_kpi_card("Total Orders", f"{total_orders:,}"), md=3),
                dbc.Col(_build_kpi_card("Total Revenue", f"{total_revenue:,.2f}"), md=3),
                dbc.Col(_build_kpi_card("Average Order Value", f"{average_order_value:,.2f}"), md=3),
                dbc.Col(_build_kpi_card("Satisfaction Rate", f"{satisfaction_rate:.1f}%"), md=3),
            ],
            className="g-3 mb-4",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Sales Overview", className="card-title"),
                                dcc.Graph(id="sales_trend_chart", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm",
                    ),
                    md=12,
                ),
            ],
            className="mb-4",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Customer Satisfaction", className="card-title"),
                                dcc.Graph(id="review_score_distribution", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm h-100",
                    ),
                    md=6,
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Delivery vs Review", className="card-title"),
                                dcc.Graph(id="delivery_vs_review", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm h-100",
                    ),
                    md=6,
                ),
            ],
            className="g-4 mb-4",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Product Performance", className="card-title"),
                                dcc.Graph(id="top_categories_chart", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm h-100",
                    ),
                    md=6,
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Customer Behavior", className="card-title"),
                                dcc.Graph(id="customer_order_frequency", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm h-100",
                    ),
                    md=6,
                ),
            ],
            className="g-4 mb-4",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Model Insights", className="card-title"),
                                dcc.Graph(id="feature_importance_chart", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm h-100",
                    ),
                    md=6,
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.H4("Model Comparison", className="card-title"),
                                dcc.Graph(id="model_comparison_chart", figure=empty_figure),
                            ]
                        ),
                        className="shadow-sm h-100",
                    ),
                    md=6,
                ),
            ],
            className="g-4 pb-4",
        ),
    ],
    fluid=True,
    className="px-4",
)
