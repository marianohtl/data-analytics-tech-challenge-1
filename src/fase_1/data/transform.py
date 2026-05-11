"""
Transformações — datasets derivados por escopo analítico.

Gera 5 datasets derivados para as trilhas analíticas:
1. growth_revenue — Crescimento e Receita
2. logistics_sla — Logística e SLA
3. behavior_payments — Comportamento e Pagamentos
4. customer_satisfaction — Satisfação do Cliente
5. opportunities — Oportunidades
"""

import logging
from datetime import datetime

import pandas as pd

from .categories import add_category_columns
from .geo import (
    enrich_orders_with_state,
    enrich_order_items_with_seller_state,
)

logger = logging.getLogger(__name__)


def transform_growth_revenue(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Dataset de Crescimento e Receita.

    Join: orders + order_items + products + payments + customers (for state)
    Colunas: order_id, customer_state (uf), order_purchase_timestamp,
             year, month, quarter, status, price, freight_value,
             payment_type, payment_value, payment_installments,
             product_category_name_pt, seller_state, total_revenue
    Derived: month_key, quarter_key, avg_ticket
    """
    logger.info("Transformando growth_revenue: %d orders", len(data["orders"]))

    orders = data["orders"].copy()
    order_items = data["order_items"].copy()
    order_payments = data["order_payments"].copy()
    products = data["products"].copy()
    customers = data["customers"].copy()

    # Enrich orders with customer state
    orders = enrich_orders_with_state(orders, customers)

    # Add category columns to products
    if "product_category_name" in products.columns:
        products = add_category_columns(products)

    # Join orders + order_items
    df = orders.merge(order_items[["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"]],
                      on="order_id", how="left")

    # Join with products for category
    df = df.merge(products[["product_id", "product_category_name_pt", "product_category_name_en"]],
                  on="product_id", how="left")

    # Enrich order_items with seller state
    df = enrich_order_items_with_seller_state(df, data["sellers"])

    # Join with payments
    df = df.merge(order_payments[["order_id", "payment_type", "payment_installments", "payment_value"]],
                  on="order_id", how="left")

    # Derived columns
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    df["year"] = df["order_purchase_timestamp"].dt.year
    df["month"] = df["order_purchase_timestamp"].dt.month
    df["quarter"] = df["order_purchase_timestamp"].dt.quarter
    df["month_key"] = df["order_purchase_timestamp"].dt.strftime("%Y-%m")
    df["quarter_key"] = df["order_purchase_timestamp"].dt.strftime("%Y-Q%q")

    # total_revenue = price + freight_value
    df["total_revenue"] = df["price"] + df["freight_value"]

    # avg_ticket per order
    order_avg = df.groupby("order_id")["total_revenue"].mean().reset_index()
    order_avg.columns = ["order_id", "avg_ticket"]
    df = df.merge(order_avg, on="order_id", how="left")

    # Normalize uf column
    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()

    logger.info("  growth_revenue: %d rows", len(df))
    return df


def transform_logistics_sla(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Dataset de Logística e SLA.

    Join: orders + order_items + order_reviews + customers (for state)
    Colunas: order_id, customer_state (uf), seller_state, timestamps, status,
             price, freight_value, review_score
    Derived: days_purchase_to_approved, days_approved_to_shipped,
             days_shipped_to_delivered, days_estimated_to_delivered,
             is_delayed, total_lead_time_days
    """
    logger.info("Transformando logistics_sla: %d orders", len(data["orders"]))

    orders = data["orders"].copy()
    order_items = data["order_items"].copy()
    order_reviews = data["order_reviews"].copy()
    customers = data["customers"].copy()
    products = data["products"].copy()

    # Enrich orders with customer state
    orders = enrich_orders_with_state(orders, customers)

    # Join orders + order_items
    df = orders.merge(order_items[["order_id", "product_id", "price", "freight_value"]],
                      on="order_id", how="left")

    # Add category columns to products
    if "product_category_name" in products.columns:
        products = add_category_columns(products)

    # Join with products for category
    df = df.merge(products[["product_id", "product_category_name_pt", "product_category_name_en"]],
                  on="product_id", how="left")

    # Join with reviews
    df = df.merge(order_reviews[["order_id", "review_id", "review_score",
                                  "review_comment_title", "review_comment_message",
                                  "review_creation_date", "review_answer_timestamp"]],
                  on="order_id", how="left")

    # Parse timestamps
    timestamp_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "review_creation_date",
        "review_answer_timestamp",
    ]
    for col in timestamp_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Derived: lead times in days
    df["days_purchase_to_approved"] = (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
    df["days_approved_to_shipped"] = (df["order_delivered_carrier_date"] - df["order_approved_at"]).dt.total_seconds() / 86400
    df["days_shipped_to_delivered"] = (df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]).dt.total_seconds() / 86400
    df["days_estimated_to_delivered"] = (df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]).dt.total_seconds() / 86400

    # Total lead time: purchase to delivery
    df["total_lead_time_days"] = (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400

    # is_delayed: delivered after estimated date
    df["is_delayed"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"])

    # Derived: month_key
    df["month_key"] = df["order_purchase_timestamp"].dt.strftime("%Y-%m")

    # Normalize uf column
    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()

    # Enrich with seller_state from order_items
    if "seller_id" in order_items.columns:
        seller_state_map = data["sellers"][["seller_id", "seller_state"]].drop_duplicates("seller_id").set_index("seller_id")["seller_state"]
        df["seller_id"] = df["seller_id"].astype(str) if "seller_id" in df.columns else ""
        df["seller_state"] = df.get("seller_id", pd.Series([], dtype=str)).map(seller_state_map).str.upper()

    logger.info("  logistics_sla: %d rows", len(df))
    return df


def transform_behavior_payments(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Dataset de Comportamento e Pagamentos.

    Join: orders + payments + customers (for state)
    Colunas: order_id, customer_id, customer_unique_id, customer_state (uf),
             timestamps, payment fields
    Derived: month_key, customer_order_count, total_spent_per_customer
    """
    logger.info("Transformando behavior_payments: %d orders", len(data["orders"]))

    orders = data["orders"].copy()
    order_payments = data["order_payments"].copy()
    customers = data["customers"].copy()

    # Enrich orders with customer state and unique_id
    orders = orders.merge(customers[["customer_id", "customer_unique_id"]],
                          on="customer_id", how="left")
    orders = enrich_orders_with_state(orders, customers)

    # Join orders + payments
    df = orders.merge(order_payments[["order_id", "payment_sequential", "payment_type",
                                       "payment_installments", "payment_value"]],
                      on="order_id", how="left")

    # Derived: month_key
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    df["month_key"] = df["order_purchase_timestamp"].dt.strftime("%Y-%m")

    # Derived: customer_order_count
    customer_order_count = df.groupby("customer_id")["order_id"].count().reset_index()
    customer_order_count.columns = ["customer_id", "customer_order_count"]
    df = df.merge(customer_order_count, on="customer_id", how="left")

    # Derived: total_spent_per_customer
    customer_total_spent = df.groupby("customer_id")["payment_value"].sum().reset_index()
    customer_total_spent.columns = ["customer_id", "total_spent_per_customer"]
    df = df.merge(customer_total_spent, on="customer_id", how="left")

    # Normalize uf column
    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()

    logger.info("  behavior_payments: %d rows", len(df))
    return df


def transform_customer_satisfaction(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Dataset de Satisfação do Cliente.

    Join: orders + order_reviews + order_items + products + customers (for state)
    Colunas: order_id, customer_state (uf), product_category_name_pt, timestamps,
             review_score, review text, price, freight_value
    Derived: days_order_to_review, is_negative_review, is_positive_review
    """
    logger.info("Transformando customer_satisfaction: %d orders", len(data["orders"]))

    orders = data["orders"].copy()
    order_reviews = data["order_reviews"].copy()
    order_items = data["order_items"].copy()
    products = data["products"].copy()
    customers = data["customers"].copy()

    # Enrich orders with customer state
    orders = enrich_orders_with_state(orders, customers)

    # Add category columns to products
    if "product_category_name" in products.columns:
        products = add_category_columns(products)

    # Join orders + reviews
    df = orders.merge(order_reviews[["order_id", "review_id", "review_score",
                                      "review_comment_title", "review_comment_message",
                                      "review_creation_date", "review_answer_timestamp"]],
                      on="order_id", how="left")

    # Join with order_items for price/freight/product_id
    df = df.merge(order_items[["order_id", "product_id", "price", "freight_value"]],
                  on="order_id", how="left")

    # Join with products for category
    df = df.merge(products[["product_id", "product_category_name_pt", "product_category_name_en"]],
                  on="product_id", how="left")

    # Parse timestamps
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    df["review_creation_date"] = pd.to_datetime(df["review_creation_date"], errors="coerce")

    # Derived: days_order_to_review
    df["days_order_to_review"] = (df["review_creation_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400

    # Derived: is_negative_review / is_positive_review
    df["is_negative_review"] = df["review_score"] <= 2
    df["is_positive_review"] = df["review_score"] >= 4

    # Derived: month_key
    df["month_key"] = df["order_purchase_timestamp"].dt.strftime("%Y-%m")

    # Normalize uf column
    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()

    logger.info("  customer_satisfaction: %d rows", len(df))
    return df


def transform_opportunities(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Dataset de Oportunidades.

    Join: orders + order_items + products + sellers + order_reviews + customers (for state)
    Colunas: order_id, customer_state (uf), seller_id, seller_state, product_id,
             category, price, freight_value, review_score, status, timestamp
    Derived: seller_avg_delivery_time, seller_avg_review_score, seller_order_count,
             category_avg_revenue, state_avg_delay_rate
    """
    logger.info("Transformando opportunities: %d orders", len(data["orders"]))

    orders = data["orders"].copy()
    order_items = data["order_items"].copy()
    order_reviews = data["order_reviews"].copy()
    products = data["products"].copy()
    customers = data["customers"].copy()

    # Enrich orders with customer state
    orders = enrich_orders_with_state(orders, customers)

    # Add category columns to products
    if "product_category_name" in products.columns:
        products = add_category_columns(products)

    # Join orders + order_items
    df = orders.merge(order_items[["order_id", "product_id", "seller_id", "price", "freight_value"]],
                      on="order_id", how="left")

    # Join with products for category
    df = df.merge(products[["product_id", "product_category_name_pt", "product_category_name_en"]],
                  on="product_id", how="left")

    # Enrich with seller_state
    df = enrich_order_items_with_seller_state(df, data["sellers"])

    # Join with reviews
    df = df.merge(order_reviews[["order_id", "review_score",
                                  "review_comment_title", "review_comment_message",
                                  "review_creation_date"]],
                  on="order_id", how="left")

    # Parse timestamps
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    df["order_delivered_customer_date"] = pd.to_datetime(df["order_delivered_customer_date"], errors="coerce")
    df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"], errors="coerce")
    df["review_creation_date"] = pd.to_datetime(df["review_creation_date"], errors="coerce")

    # Derived: is_delayed
    df["is_delayed"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"])

    # Derived: total_revenue = price + freight_value
    df["total_revenue"] = df["price"] + df["freight_value"]

    # Derived: total_lead_time_days
    df["total_lead_time_days"] = (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400

    # Derived: seller metrics
    # seller_avg_delivery_time
    seller_delivery = df.groupby("seller_id")["total_lead_time_days"].mean().reset_index()
    seller_delivery.columns = ["seller_id", "seller_avg_delivery_time"]

    # seller_avg_review_score
    seller_review = df.groupby("seller_id")["review_score"].mean().reset_index()
    seller_review.columns = ["seller_id", "seller_avg_review_score"]

    # seller_order_count
    seller_orders = df.groupby("seller_id")["order_id"].count().reset_index()
    seller_orders.columns = ["seller_id", "seller_order_count"]

    # Merge seller metrics
    df = df.merge(seller_delivery, on="seller_id", how="left")
    df = df.merge(seller_review, on="seller_id", how="left")
    df = df.merge(seller_orders, on="seller_id", how="left")

    # category_avg_revenue
    cat_revenue = df.groupby("product_category_name_pt")["total_revenue"].mean().reset_index()
    cat_revenue.columns = ["product_category_name_pt", "category_avg_revenue"]
    df = df.merge(cat_revenue, on="product_category_name_pt", how="left")

    # state_avg_delay_rate
    state_delay = df.groupby("customer_state")["is_delayed"].mean().reset_index()
    state_delay.columns = ["customer_state", "state_avg_delay_rate"]
    df = df.merge(state_delay, on="customer_state", how="left")

    # Normalize uf column
    if "customer_state" in df.columns:
        df["customer_state"] = df["customer_state"].astype(str).str.strip().str.upper()

    logger.info("  opportunities: %d rows", len(df))
    return df


def transform_all(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Aplica todas as transformações e retorna os 5 datasets derivados.

    Chama:
    - transform_growth_revenue
    - transform_logistics_sla
    - transform_behavior_payments
    - transform_customer_satisfaction
    - transform_opportunities
    """
    logger.info("Iniciando pipeline de transformações completo")

    transforms = {
        "growth_revenue": transform_growth_revenue,
        "logistics_sla": transform_logistics_sla,
        "behavior_payments": transform_behavior_payments,
        "customer_satisfaction": transform_customer_satisfaction,
        "opportunities": transform_opportunities,
    }

    result = {}
    for name, transform_fn in transforms.items():
        logger.info("Executando transformação: %s", name)
        result[name] = transform_fn(data)

    logger.info("Transformações concluídas: %d datasets derivados", len(result))
    return result
