// Кодирование текста детекторами, версия 26, на Kotlin (перенос страницы text_detectors/detectors-encoding-26.html).
// Сборка: gradlew jar (без сети: gradlew --offline jar) → build/libs/text-detectors.jar — java -jar … <команда>.
plugins {
    kotlin("jvm") version "2.4.10"
}

group = "damp.text"
version = "26"

repositories {
    mavenCentral()
}

kotlin {
    jvmToolchain(18)
}

tasks.jar {
    archiveFileName.set("text-detectors.jar")
    manifest { attributes["Main-Class"] = "damp.text.detectors.MainKt" }
    duplicatesStrategy = DuplicatesStrategy.EXCLUDE
    from(configurations.runtimeClasspath.get().map { if (it.isDirectory) it else zipTree(it) })
}
