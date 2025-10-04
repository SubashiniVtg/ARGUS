document.getElementById("search").addEventListener("keypress", function(e){
  if(e.key==="Enter"){
    let q=this.value.toLowerCase();
    if(q.includes("video")) window.location="/";
    if(q.includes("speech")) window.location="/";
    if(q.includes("image")) window.location="/";
    if(q.includes("chat")) window.location="/chat";
  }
});
