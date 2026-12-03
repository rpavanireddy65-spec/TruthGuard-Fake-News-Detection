function checkNews() {

    let news = document
        .getElementById("newsInput")
        .value.trim();

    let result = document.getElementById("result");

    if (news.length < 20) {

        result.innerHTML =
            "Please enter a longer news article.";

        result.style.background = "#fff3cd";

        return;
    }

    result.innerHTML =
        "⏳ Please use the Python AI model for actual analysis.";

    result.style.background = "#e3f2fd";

}