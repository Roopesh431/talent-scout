from typing import Literal, Optional
from pydantic import BaseModel, Field


class Intake(BaseModel):
    role: str
    location: str
    country_code: str = Field(description="Adzuna 2-letter country code: us, gb, in, au, ca, de, fr, sg...")
    seniority: Optional[str] = None
    remote: Optional[bool] = None
    currency: Optional[str] = None
    questions: list[str] = Field(default_factory=list, description="1-3 clarifying questions if ambiguous, else empty")


class SearchPlan(BaseModel):
    titles: list[str] = Field(description="2-4 realistic job title variants")
    where: str = Field(description="Adzuna 'where' string (city/state); empty string for country-wide")
    max_days_old: int = 30
    target: int = 100


class PostingSkills(BaseModel):
    idx: int
    skills: list[str]


class BatchSkills(BaseModel):
    rows: list[PostingSkills]


class Insight(BaseModel):
    finding: str
    postings_behind: int
    confidence: Literal["High", "Medium", "Low"]


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    lead_skills: list[str]


class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: list[str] = Field(default_factory=list)
