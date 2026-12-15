"""Настройки сервиса. Секреты читаются только из окружения."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

GIGACHAT_CHAT_COMPLETIONS_URL = "https://api.aistudio.giga.chat/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 60.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gigachat_api_key: SecretStr = SecretStr("")
    gigachat_default_model: str = "GigaChat-4-37B-A4B"
    gigachat_ca_bundle: str = ""
    # Явный флаг локальной отладки. Только он может выключить проверку TLS.
    gigachat_tls_insecure: bool = False
    # Каталог синтетики, отказов и расчётов. Открытый seed туда не записывается.
    app_data_dir: str = "data/runtime"
    gigachat_max_concurrency: int = 2
    gigachat_min_interval_seconds: float = 0.0

    def api_key(self) -> str:
        return self.gigachat_api_key.get_secret_value().strip()

    def tls_verify(self) -> bool | str:
        """True — проверка по умолчанию, путь — корневой сертификат Минцифры, False — только локальная отладка."""
        if self.gigachat_tls_insecure:
            return False
        ca_bundle = self.gigachat_ca_bundle.strip()
        if ca_bundle:
            return ca_bundle
        return True


def get_settings() -> Settings:
    return Settings()
