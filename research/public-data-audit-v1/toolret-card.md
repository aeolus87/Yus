---
dataset_info:
  config_name: ToolRet-Training-20w
  features:
  - name: query
    dtype: string
  - name: id
    dtype: string
  - name: prompt
    dtype: string
  - name: positive
    sequence: string
  - name: negative
    sequence: string
  splits:
  - name: train
    num_bytes: 2874294014
    num_examples: 208826
  download_size: 920232186
  dataset_size: 2874294014
configs:
- config_name: ToolRet-Training-20w
  data_files:
  - split: train
    path: ToolRet-Training-20w/train-*
---




🔧 Retrieving useful tools from a large-scale toolset is an important step for Large language model (LLMs) in tool learning. This project (ToolRet) contribute to (i) _the first comprehensive tool retrieval benchmark_ to systematically evaluate existing information retrieval (IR) models on tool retrieval tasks; and (ii) a large-scale training dataset to optimize the expertise of IR models on this tool retrieval task.
See the official [Github](https://github.com/mangopy/tool-retrieval-benchmark) for more details.

This dataset provide the ToolRet-training in our paper. Here is an example for a clear illustration.

```json
{
    "query": "What is the straddle data for Alphabet Inc. (ticker: GOOGL) and what are the latest popular ideas on Trading View for the US stock market?",
    "prompt": "Given a `stock market data` and `popular ideas retrieval` task, retrieve tools that can provide straddle data for a given stock ticker and fetch the latest popular ideas on Trading View for the US stock market.",
    "id": "train_0",
    "positive": [
        "{\"name\": \"straddle\", \"description\": \"This function retrieves the straddle data for a given stock ticker from the RapidAPI stock and options trading data provider.\", \"parameters\": {\"ticker\": {\"description\": \"The stock ticker symbol for which to retrieve straddle data.\", \"type\": \"str\", \"default\": \"intc\"}}}",
        "{\"name\": \"ideas_list\", \"description\": \"Fetches a list of ideas/posts with various filtering and sorting options.\", \"parameters\": {\"locale\": {\"description\": \"The language code for the ideas/posts. Default is 'en'.\", \"type\": \"str\", \"default\": \"en\"}, \"category\": {\"description\": \"Filter by category. Options are 'picked', 'newest', 'popular'.\", \"type\": \"str, optional\", \"default\": \"\"}, \"stock_country\": {\"description\": \"The country code for stock-related ideas. Only applicable if the market is 'stock'. Default is 'us'.\", \"type\": \"str\", \"default\": \"us\"}, \"page\": {\"description\": \"The page index for pagination. Default is 1.\", \"type\": \"int\", \"default\": \"1\"}, \"per_page\": {\"description\": \"The number of items per page for pagination. Default is 20.\", \"type\": \"int\", \"default\": \"20\"}, \"market\": {\"description\": \"The market type. Options are 'bond', 'futures', 'index', 'forex', 'bitcoin', 'stock'.\", \"type\": \"str, optional\", \"default\": \"\"}, \"symbol\": {\"description\": \"Filter ideas/posts related to the specified symbol (e.g., 'NASDAQ:AAPL').\", \"type\": \"str, optional\", \"default\": \"\"}, \"sort\": {\"description\": \"Sorting option. Options are 'latest_popular', 'recent', 'picked_time'. Default is 'latest_popular'.\", \"type\": \"str\", \"default\": \"latest_popular\"}}}"
    ],
    "negative": [
        "{\"name\": \"ideas_get_view_count\", \"description\": \"Fetches the view count for a specific idea post from the Trading View API.\", \"parameters\": {\"uuid\": {\"description\": \"The unique identifier for an idea, as returned by the /ideas/list endpoint.\", \"type\": \"str\", \"default\": \"CRK6Iv51\"}, \"lang\": {\"description\": \"The language code for the response. Default is 'en'.\", \"type\": \"str, optional\", \"default\": \"en\"}}}",
        "{\"name\": \"ideas_get_replies\", \"description\": \"Fetch replies relating to an idea post and its comments from the trading-view API.\", \"parameters\": {\"is_id\": {\"description\": \"The ID associated with the idea.\", \"type\": \"str\", \"default\": \"9069097\"}, \"uuid\": {\"description\": \"The unique identifier for the idea, typically the value of the image_url field returned in the /ideas/list endpoint.\", \"type\": \"str\", \"default\": \"jfQJOSwt\"}, \"lang\": {\"description\": \"The language code for the response. Defaults to 'en'.\", \"type\": \"str, optional\", \"default\": \"en\"}}}",
        "{\"name\": \"ideas_get_comments\", \"description\": \"Fetches comments related to an idea post from the TradingView API.\", \"parameters\": {\"uuid\": {\"description\": \"The unique identifier of the idea post obtained from the `.../ideas/list` endpoint.\", \"type\": \"str\", \"default\": \"CRK6Iv51\"}, \"lang\": {\"description\": \"The language code for the comments. Defaults to 'en'.\", \"type\": \"str, optional\", \"default\": \"en\"}}}",
        "{\"name\": \"options_prices\", \"description\": \"Fetch current options data given the input parameters.\", \"parameters\": {\"type\": {\"description\": \"The type of option contract ('Call' or 'Put').\", \"type\": \"str\", \"default\": \"Call\"}, \"symbol\": {\"description\": \"The symbol of the asset to look for, e.g., 'AAPL' (Apple Inc), 'MSFT' (Microsoft).\", \"type\": \"str\", \"default\": \"AAPL\"}, \"min_strike\": {\"description\": \"A lower bound for the strike price. Default is 50. If provided, the strike range [min_strike, max_strike] takes priority over the strike parameter.\", \"type\": \"int, optional\", \"default\": \"50\"}, \"min_expiry\": {\"description\": \"A lower bound for the expiration date in the format 'YYYY-MM-DD'. Default is '2021-05-21'. If provided, the expiry range [min_expiry, max_expiry] takes priority over the expiration parameter.\", \"type\": \"str, optional\", \"default\": \"2021-05-21\"}, \"max_expiry\": {\"description\": \"An upper bound for the expiration date in the format 'YYYY-MM-DD'. Default is '2023-12-14'. If provided, the expiry range [min_expiry, max_expiry] takes priority over the expiration parameter.\", \"type\": \"str, optional\", \"default\": \"2023-12-14\"}, \"max_strike\": {\"description\": \"An upper bound for the strike price. Default is 90. If provided, the strike range [min_strike, max_strike] takes priority over the strike parameter.\", \"type\": \"int, optional\", \"default\": \"90\"}, \"strike\": {\"description\": \"A lower bound for the strike price. Default is 50. If provided, the strike range [min_strike, max_strike] takes priority over the strike parameter.\", \"type\": \"int, optional\", \"default\": \"122.00\"}, \"expiration\": {\"description\": \"The expiration date of the option in the format 'YYYY-MM-DD'. Default is '2023-12-14'.\", \"type\": \"str, optional\", \"default\": \"2023-12-14\"}}}",
        "{\"name\": \"options_stock\", \"description\": \"Fetch option data for a specific stock, ETF, or index.\", \"parameters\": {\"symbol\": {\"description\": \"The stock symbol to retrieve option data for. Default is 'AAPL'.\", \"type\": \"str\", \"default\": \"AAPL\"}, \"expiration\": {\"description\": \"The expiration date for the options in UNIX timestamp format. Default is '1705622400'.\", \"type\": \"str\", \"default\": \"1705622400\"}}}",
        "{\"name\": \"options_historical\", \"description\": \"Returns historical options data based on the given parameters.\", \"parameters\": {\"expiration\": {\"description\": \"The expiration date of the option in the format YYYY-mm-dd, e.g., '2018-04-20'.\", \"type\": \"str\", \"default\": \"2018-04-20\"}, \"type\": {\"description\": \"The type of option contract, either 'Call' or 'Put'.\", \"type\": \"str\", \"default\": \"Call\"}, \"strike\": {\"description\": \"The strike price of the option, e.g., 100.\", \"type\": \"int\", \"default\": \"100\"}, \"symbol\": {\"description\": \"The symbol of the asset, e.g., 'AAPL' for Apple Inc, 'MSFT' for Microsoft.\", \"type\": \"str\", \"default\": \"AAPL\"}}}",
        "{\"name\": \"options\", \"description\": \"Fetches stock and options trading data for the given ticker symbol using the RapidAPI service.\", \"parameters\": {\"ticker\": {\"description\": \"The ticker symbol for the U.S. trading stock or ETF.\", \"type\": \"str\", \"default\": \"aapl\"}, \"x_rapidapi_proxy_secret\": {\"description\": \"The RapidAPI proxy secret for authentication. Defaults to 'a755b180-f5a9-11e9-9f69-7bf51e845926'.\", \"type\": \"str, optional\", \"default\": \"a755b180-f5a9-11e9-9f69-7bf51e845926\"}}}",
        "{\"name\": \"get_5_history\", \"description\": \"Fetches historical stock data including open, high, low, close prices, and trading volume.\", \"parameters\": {\"startdate\": {\"description\": \"The start date for fetching historical data in 'YYYY-MM-DD' format. Default is '2023-02-01'.\", \"type\": \"str\", \"default\": \"2023-02-01\"}, \"keyword\": {\"description\": \"The stock symbol for which to fetch historical data. Default is 'GOOG'.\", \"type\": \"str\", \"default\": \"GOOG\"}}}",
        "{\"name\": \"symbols_get_option_expirations\", \"description\": \"Fetches the option expiration dates for a given symbol from the Seeking Alpha API.\", \"parameters\": {\"symbol\": {\"description\": \"The stock symbol to query for option expiration data.\", \"type\": \"str\", \"default\": \"aapl\"}}}",
        "{\"name\": \"get_7_latest\", \"description\": \"Gets the 7 latest updates for a specified stock keyword.\", \"parameters\": {\"keyword\": {\"description\": \"The stock symbol or keyword to search for. Defaults to 'GOOG'.\", \"type\": \"str\", \"default\": \"GOOG\"}}}",
        "{\"name\": \"auto_complete_deprecated\", \"description\": \"Fetches suggestions for a given term or phrase from the Trading View API.\", \"parameters\": {\"text\": {\"description\": \"Any term or phrase for which to get suggestions.\", \"type\": \"str\", \"default\": \"tesla\"}, \"type\": {\"description\": \"The category of suggestions to retrieve, one of the following:\", \"type\": \"str, optional\", \"default\": \"\"}, \"lang\": {\"description\": \"The language code for the suggestions. Defaults to 'en'.\", \"type\": \"str, optional\", \"default\": \"en\"}, \"exchange\": {\"description\": \"The exchange code as provided by the Trading View API's exchanges list endpoint.\", \"type\": \"str, optional\", \"default\": \"\"}}}",
        "{\"name\": \"get_the_stock_history_by_exchange_code_and_stock_code\", \"description\": \"Fetches the stock history for a specific stock on a given date using the exchange code and stock code.\", \"parameters\": {\"date\": {\"description\": \"The date for which to fetch the stock history in YYYY-MM-DD format.\", \"type\": \"str\", \"default\": \"2023-02-01\"}, \"exchangecode\": {\"description\": \"The code representing the stock exchange (e.g., NASDAQ).\", \"type\": \"str\", \"default\": \"NASDAQ\"}, \"stockcode\": {\"description\": \"The code representing the specific stock (e.g., AAPL).\", \"type\": \"str\", \"default\": \"GOOG\"}}}",
        "{\"name\": \"market_trends\", \"description\": \"Fetch the latest market trends and relevant news based on the specified trend type.\", \"parameters\": {\"trend_type\": {\"description\": \"The type of trend to retrieve. Supported trend types include:\", \"type\": \"str\", \"default\": \"\"}, \"country\": {\"description\": \"The country for which to fetch trends, specified as a 2-letter country code (ISO 3166). Default is 'us'.\", \"type\": \"str, optional\", \"default\": \"us\"}, \"language\": {\"description\": \"The language to use for the results, specified as a 2-letter language code (ISO 639-1). Default is 'en'.\", \"type\": \"str, optional\", \"default\": \"en\"}}}",
        "{\"name\": \"get_1_autocomplete\", \"description\": \"Fetch autocomplete suggestions for a given stock ticker or company name using the RapidAPI Stock Exchange service.\", \"parameters\": {\"keyword\": {\"description\": \"The stock ticker or company name to search for. Defaults to 'GOOG'.\", \"type\": \"str, optional\", \"default\": \"GOOG\"}}}",
        "{\"name\": \"get_6_daily\", \"description\": \"Fetches daily stock data for a given keyword from a specified start date using the Toolbench RapidAPI.\", \"parameters\": {\"startdate\": {\"description\": \"The start date for the stock data in 'YYYY-MM-DD' format. Defaults to '2023-02-01'.\", \"type\": \"str\", \"default\": \"2023-02-01\"}, \"keyword\": {\"description\": \"The stock symbol or keyword to query. Defaults to 'GOOG'.\", \"type\": \"str\", \"default\": \"GOOG\"}}}"
    ]
}
```

The ToolRet-Training contains more than 20W+ training data. For each, we pair the input query with an instruction, which is generated by extremely large languge models. This instruction-augmented dataset can fully support the traiing (e.g., instruction tuning or instruction-tuned information retrieval) in tool retrieval and related topics.



# Citation
```txt
@inproceedings{shi2025retrieval,
  title={Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models},
  author={Shi, Zhengliang and Wang, Yuhan and Yan, Lingyong and Ren, Pengjie and Wang, Shuaiqiang and Yin, Dawei and Ren, Zhaochun},
  booktitle={Proceedings of the 63nd Annual Meeting of the Association for Computational Linguistics},
  year={2025}
}
```
