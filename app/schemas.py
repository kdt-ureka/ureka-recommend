import unicodedata
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    genreIds: list[str] = Field(default_factory=list, max_length=100)
    ottProviderIds: list[str] = Field(default_factory=list, max_length=100)
    eraIds: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("genreIds", "ottProviderIds", "eraIds")
    @classmethod
    def ids(cls, values: list[str]) -> list[str]:
        values = [str(UUID(x)) for x in values]
        if len(set(values)) != len(values):
            raise ValueError("Duplicate IDs")
        for value in values:
            UUID(value)
        return values


class Conditions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    genreIds: list[str] = Field(default_factory=list, max_length=100)
    situationIds: list[str] = Field(default_factory=list, max_length=100)
    moodIds: list[str] = Field(default_factory=list, max_length=100)
    minRuntimeMinutes: int | None = Field(default=None, ge=0, le=600)
    maxRuntimeMinutes: int | None = Field(default=None, ge=0, le=600)
    excludeWatched: bool = False

    @field_validator("genreIds", "situationIds", "moodIds")
    @classmethod
    def ids(cls, values: list[str]) -> list[str]:
        return Preferences.ids(values)

    @model_validator(mode="after")
    def valid_conditions(self) -> "Conditions":
        if any(getattr(self, key) is None for key in self.model_fields_set):
            raise ValueError("Explicit null is not a reset")
        if (
            self.minRuntimeMinutes is not None
            and self.maxRuntimeMinutes is not None
            and self.minRuntimeMinutes > self.maxRuntimeMinutes
        ):
            raise ValueError("Invalid range")
        return self


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contractVersion: Literal["recommend-search-v2"]
    requestId: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    deadlineAt: datetime
    query: str = Field(min_length=1, max_length=2000)
    preferences: Preferences
    conditions: Conditions
    excludedContentIds: list[str] = Field(max_length=1000)
    targetCount: StrictInt = Field(ge=1, le=3)

    @field_validator("query")
    @classmethod
    def normalized(cls, value: str) -> str:
        value = unicodedata.normalize("NFC", value).strip()
        if not value:
            raise ValueError("Blank query")
        return value

    @field_validator("deadlineAt")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("Timezone required")
        return value

    @field_validator("excludedContentIds")
    @classmethod
    def ids(cls, values: list[str]) -> list[str]:
        return Preferences.ids(values)


class Candidate(BaseModel):
    contentId: UUID
    evidence: list[str]


class SearchResponse(BaseModel):
    contractVersion: Literal["recommend-search-v2"] = "recommend-search-v2"
    candidates: list[Candidate] = Field(max_length=3)
    metadata: dict


class ErrorInfo(BaseModel):
    code: str
    message: str
    details: list[dict[str, str]]


class ErrorEnvelope(BaseModel):
    error: ErrorInfo
    meta: dict[str, str]
