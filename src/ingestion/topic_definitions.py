
"""Approved semantic topic taxonomy for Select Code Sales Chatbot.

This module defines the only topic labels the LLM classifier may return.
It does not classify chunks, detect intent, or infer product capabilities.
"""

TOPIC_DEFINITIONS = {
    "company_profile": (
        "General information about Select Code itself, such as company "
        "background, history, locations, experience, and customers."
    ),
    "company_services": (
        "Services offered by Select Code as a company, apart from the "
        "specific built-in features of its products."
    ),
    "product_overview": (
        "A general introduction to Select POS or Select ERP, including "
        "its purpose, overall scope, and primary use cases."
    ),
    "pricing": (
        "Documented prices, fees, costs, and prices of products or modules."
    ),
    "licensing_ownership": (
        "Software ownership, purchase versus subscription, licensing, "
        "renewal, and documented license conditions."
    ),
    "support_maintenance": (
        "Technical support, maintenance, software updates, and support "
        "terms after purchase."
    ),
    "training": (
        "Training, onboarding, and teaching users how to operate the software."
    ),
    "demo_trial": (
        "Product demonstrations, trial access, and documented trial conditions."
    ),
    "branches_warehouses_companies": (
        "Managing multiple companies, branches, and warehouses, including "
        "documented limits and organizational structure."
    ),
    "users_permissions": (
        "User accounts, access control, roles, and permissions."
    ),
    "cashiers_shifts": (
        "Cashier operations, opening and closing shifts, and shift settlement."
    ),
    "deployment_connectivity": (
        "Deployment and operating environment, local or cloud operation, "
        "internet connectivity, and documented offline capabilities."
    ),
    "backup_recovery": (
        "Data backups, restoring data, and documented data-recovery processes."
    ),
    "data_migration": (
        "Moving existing business data into the software, including "
        "documented imports from legacy systems or spreadsheets."
    ),
    "external_integrations": (
        "Connecting the product to external systems, services, or applications."
    ),
    "sales_invoicing": (
        "Creating and managing sales transactions and sales invoices."
    ),
    "sales_returns": (
        "Sales returns and the processing of returned items."
    ),
    "sales_discounts_promotions": (
        "Sales discounts, promotional offers, and rules affecting selling prices."
    ),
    "payment_methods": (
        "Methods used to pay invoices, including documented split payments "
        "using more than one payment method."
    ),
    "credit_sales_receivables": (
        "Credit sales, customer debts, receivables, outstanding balances, "
        "and collection of amounts owed."
    ),
    "inventory_items": (
        "Creating and maintaining product or item records and their attributes."
    ),
    "inventory_operations": (
        "Stock quantities and movements, stocktaking, warehouse transfers, "
        "and inventory-level monitoring."
    ),
    "inventory_valuation": (
        "Inventory costing and valuation methods such as FIFO, LIFO, "
        "or average cost when explicitly discussed."
    ),
    "units_conversions": (
        "Units of measurement and conversions between units, packages, "
        "cartons, or other documented units."
    ),
    "barcodes_scanning": (
        "Barcode identifiers, barcode reading, scanners, and scanning workflows."
    ),
    "item_pricing": (
        "Item selling prices, price lists, and different prices for items "
        "or units, rather than the price of the software."
    ),
    "purchase_management": (
        "Purchase transactions, purchase invoices, and the purchasing workflow."
    ),
    "customers_suppliers": (
        "Maintaining customer and supplier records and their basic information."
    ),
    "expenses": (
        "Recording and managing business operating or administrative expenses."
    ),
    "accounting_finance": (
        "General accounting and financial operations not better represented "
        "by a more specific topic."
    ),
    "reports_analytics": (
        "Business reports, summaries, and analysis of sales, inventory, "
        "purchases, profit, or other documented performance measures."
    ),
    "printing_devices": (
        "Printers, printing devices, invoices, receipts, kitchen tickets, "
        "and other documented printing workflows."
    ),
    "hr_payroll": (
        "Human resources, employee administration, and payroll management."
    ),
    "manufacturing_production": (
        "Manufacturing, production, assembly, production orders, and "
        "documented production-related processes."
    ),
    "installments": (
        "Installment sales or payments, installment schedules, and "
        "installment-management functionality."
    ),
    "projects_contracting": (
        "Project management and contracting-related business operations."
    ),
    "fixed_assets": (
        "Recording and managing business fixed assets and related operations."
    ),
    "tourism": (
        "Software functionality specifically related to tourism businesses."
    ),
    "rental_management": (
        "Managing rental businesses and their documented rental operations."
    ),
    "restaurant_cafe": (
        "Restaurant and cafe workflows, including tables, orders, and "
        "kitchen operations."
    ),
    "delivery": (
        "Delivery orders, delivery representatives, and delivery workflows."
    ),
    "perfume_business": (
        "Perfume-business requirements and specialized features such as "
        "documented perfume formulations or mixtures."
    ),
    "ceramics_business": (
        "Ceramics-business requirements and specialized handling of "
        "ceramics-related units or workflows."
    ),
    "business_suitability": (
        "Whether a product fits a particular business type, size, or "
        "operational scenario."
    ),
    "business_requirements": (
        "Information needed to understand or qualify a customer's business, "
        "such as activity, branches, warehouses, users, and current workflow."
    ),
    "product_comparison": (
        "Substantive comparison between Select POS and Select ERP, "
        "including differences relevant to choosing between them."
    ),
    "websites": (
        "Website design, development, or related website services."
    ),
    "custom_software": (
        "Developing custom software or bespoke solutions for client needs."
    ),
    "mobile_apps": (
        "Developing mobile applications or providing mobile-app development services."
    ),
}

ALLOWED_TOPICS = frozenset(TOPIC_DEFINITIONS)

assert len(TOPIC_DEFINITIONS) == 49, (
    f"Expected 49 approved topics, found {len(TOPIC_DEFINITIONS)}"
)

assert len(ALLOWED_TOPICS) == len(TOPIC_DEFINITIONS), (
    "Duplicate topic labels detected."
)
