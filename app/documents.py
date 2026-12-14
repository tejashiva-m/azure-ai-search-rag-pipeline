"""Sample enterprise documents, chunking, and chunk metadata.

In a real Azure deployment these documents would come from enterprise data
sources (SharePoint libraries, Azure Blob Storage, databases) and be loaded
into Azure AI Search by an indexer. Here they are bundled sample passages so
the pipeline runs locally with no Azure account.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str = "sample-enterprise-docs"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        id="hr-pto-policy",
        title="PTO and Leave Policy",
        text=(
            "Employees accrue paid time off (PTO) at a rate of 15 days per year "
            "during the first three years of service and 20 days per year after "
            "that. PTO requests must be submitted in the HR portal at least two "
            "weeks in advance and approved by your manager. Up to five unused "
            "PTO days may carry over into the next calendar year; any additional "
            "accrued leave is forfeited on December 31. Sick leave is tracked "
            "separately and does not require advance approval, but employees "
            "must notify their manager before the start of the workday."
        ),
    ),
    Document(
        id="benefits-enrollment",
        title="Health Benefits Enrollment",
        text=(
            "New employees must complete health benefits enrollment within 30 "
            "days of their start date. The company offers medical, dental, and "
            "vision insurance plans, a health savings account (HSA) with an "
            "employer contribution, and a 401(k) retirement plan with matching. "
            "Open enrollment for insurance changes happens every November, with "
            "elections taking effect on January 1. Qualifying life events such "
            "as marriage or the birth of a child allow mid-year benefits changes "
            "within 30 days of the event through the benefits portal."
        ),
    ),
    Document(
        id="it-support-vpn-password",
        title="IT Support: VPN and Password Reset",
        text=(
            "To reset your password, use the self-service password reset portal "
            "and verify your identity with the authenticator app for multi-factor "
            "authentication (MFA). Passwords must be at least 14 characters and "
            "expire every 90 days. For VPN access, install the company VPN client "
            "and sign in with your corporate credentials plus MFA. If the VPN "
            "client shows error code VPN-503, restart the client, check that your "
            "system clock is correct, and contact the IT help desk if the error "
            "persists. The help desk is available weekdays from 7 a.m. to 7 p.m."
        ),
    ),
    Document(
        id="security-policy",
        title="Information Security Policy",
        text=(
            "All employees must complete annual security awareness training. "
            "Report suspected phishing emails using the report-phishing button "
            "in Outlook and never click links or open attachments from unknown "
            "senders. Multi-factor authentication is required for all corporate "
            "systems, and credentials must never be shared. Data classified as "
            "confidential must be encrypted in transit and at rest, and security "
            "incidents must be reported to the security team within one hour of "
            "discovery so the incident response process can begin."
        ),
    ),
    Document(
        id="onboarding-guide",
        title="New Hire Onboarding Guide",
        text=(
            "Welcome aboard. Your laptop and accessories are shipped to arrive "
            "before your first day, and your accounts are provisioned the Friday "
            "before you start. During your first week you will attend orientation "
            "sessions covering company values, security training, and benefits "
            "enrollment. Every new hire is assigned an onboarding buddy from "
            "their team. Your manager will schedule a 30-60-90 day plan review, "
            "and HR checks in at the end of week one to confirm your equipment, "
            "access, and payroll setup are complete."
        ),
    ),
    Document(
        id="expense-policy",
        title="Expense Reimbursement Policy",
        text=(
            "Submit expense reports with itemized receipts within 30 days of the "
            "purchase through the expense management system. Business travel, "
            "client meals, and approved software subscriptions are reimbursable. "
            "Expenses over 500 dollars require manager pre-approval before the "
            "purchase. Reimbursement is paid through payroll within two pay "
            "cycles after approval. Keep receipts for all expenses over 25 "
            "dollars; credit card statements alone are not sufficient documentation "
            "for reimbursement."
        ),
    ),
    Document(
        id="remote-work-policy",
        title="Remote Work Policy",
        text=(
            "Employees in hybrid roles work from the office three days per week "
            "and may work remotely on the remaining days with manager approval. "
            "Core collaboration hours are 10 a.m. to 3 p.m. in your local time "
            "zone. Remote employees receive a one-time home office stipend for a "
            "desk, chair, and monitor. Company data must only be accessed over "
            "the VPN from a managed device, and employees must be reachable on "
            "Teams during core hours when working from home."
        ),
    ),
    Document(
        id="sharepoint-documents",
        title="Enterprise Document Management",
        text=(
            "Official company documents are stored in SharePoint document "
            "libraries with metadata for department, document type, and retention "
            "category. Version history is enabled on all libraries, and "
            "co-authoring is supported for Word, Excel, and PowerPoint files. "
            "Documents containing confidential data must use sensitivity labels "
            "and restricted sharing links. Retention policies automatically "
            "archive financial records after seven years. Search across "
            "SharePoint libraries uses the same metadata to filter results by "
            "department and document type."
        ),
    ),
]


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping character windows, breaking on spaces.

    chunk_size and overlap are measured in characters (approximately; chunks
    break at the nearest word boundary so they stay readable).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            # Break at the last space in the second half of the window.
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        # Step back by `overlap` characters, then align to a word boundary.
        next_start = max(end - overlap, start + 1)
        space = normalized.find(" ", next_start)
        if space != -1 and space < end:
            next_start = space + 1
        start = max(next_start, start + 1)
    return chunks


def chunk_document(
    document: Document, chunk_size: int = 400, overlap: int = 80
) -> list[Chunk]:
    pieces = chunk_text(document.text, chunk_size=chunk_size, overlap=overlap)
    return [
        Chunk(
            chunk_id=f"{document.id}::chunk-{i}",
            doc_id=document.id,
            title=document.title,
            source=document.source,
            text=piece,
            metadata={"chunk_index": i, "total_chunks": len(pieces)},
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_documents(
    documents: list[Document], chunk_size: int = 400, overlap: int = 80
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        )
    return chunks
