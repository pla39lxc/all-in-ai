import typer
from ..client import FSClient
from ..utils import *
from typing_extensions import Annotated

app = typer.Typer()
client = FSClient()



@app.command("create", help='在指定知识库指定目录下创建文档')
def create(
    kbId: Annotated[str, typer.Option(help="指定知识库id")] = "",
    categoryId: Annotated[str, typer.Option(help="指定目录id")] = "",
    title: Annotated[str, typer.Option(help="指定文件标题")] = "",
    fileType: Annotated[str, typer.Option(help="指定文件类型（txt、md、html、docx等）")] = "",
    isPublic: Annotated[str, typer.Option(help="是否公开")] = "",
    content: Annotated[str, typer.Option(help="指定文件内容")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):
    res = client.post(path="/unity/fs/file/create", json={
        "kbId": kbId,
        "categoryId": categoryId,
        "title": title,
        "content": content,
        "fileType": fileType,
        "isPublic": isPublic
        }, token=token)
    success(f"File created successfully")
    print(f"  ID:    {res.get('result', 'N/A')}")
    print(f"  Title: {res.get('title', title)}")


@app.command("upload", help="在指定知识库指定目录下上传文档")
def upload(
    filePath: Annotated[str, typer.Option(help="指定上传文档的路径（本地路径）")] = "",
    kbId: Annotated[str, typer.Option(help="指定知识库id")] = "",
    categoryId: Annotated[str, typer.Option(help="指定目录id")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    with open(filePath, "rb") as f:
        client.upload(
            path="/unity/fs/file/upload",
            files={"files": f},
            data={
                "kbId": kbId,
                "categoryId": categoryId
            }, token=token
        )
    success(f"File uploaded successfully")
    print(f"  Path: {filePath}")



@app.command("rename", help="重命名文档")
def rename(
    id: Annotated[str, typer.Option(help="指定文档id")] = "",
    name: Annotated[str, typer.Option(help="指定重命名后的文档名称")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/file/rename", json={"id": id, "name": name}, token=token)
    success(f"File renamed successfully")
    print(f"  ID:   {id}")
    print(f"  Name: {name}")


@app.command("mv", help="移动文档")
def move(
    id: Annotated[str, typer.Option(help="指定文档id")] = "",
    targetCategoryId: Annotated[str, typer.Option(help="指定目标目录id")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    client.post(path="/unity/fs/file/move", json={
        "id": id,
        "targetCategoryId": targetCategoryId
    }, token=token)
    success(f"File moved successfully")
    print(f"  ID:              {id}")
    print(f"  Target Category: {targetCategoryId}")

@app.command("find", help="在指定知识库中搜索文件")
def find(
    keyword: Annotated[str, typer.Option(help="指定搜索的关键词")] = "",
    kbId: Annotated[str, typer.Option(help="指定知识库id")] = "",
    fileType: Annotated[str, typer.Option(help="指定文档类型")] = "",
    token: Annotated[str, typer.Option(help="授权token")] = ""):

    res = client.post(path="/unity/fs/file/search", json={
        "keyword": keyword,
        "kbId": kbId,
        "fileType": fileType
    }, token=token)


    headers = ["ID", "Title", "URL"]
    rows = []
    for doc in res['result']:
        rows.append([
            doc["id"],
            doc["title"],
            doc["url"]
        ])

    format_table(headers, rows)
    print(f"\n{Colors.BLUE}Total: {len(res)} file(s){Colors.END}")
